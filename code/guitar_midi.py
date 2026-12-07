"""Stream a clean guitar DI channel or WAV into the MFP Guitar MIDI input."""

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import queue
import sys
import tempfile
import time

import mido

from guitar_port import GUITAR_PORT, GUITAR_REPLY, is_guitar_port, is_guitar_reply
from guitar_tracker import GuitarTracker
from guitar_voice import GuitarBank, GuitarPlayer


def open_guitar_port(*, receive=None):
    if receive is None:
        label, match, names, open_port, options = GUITAR_PORT, is_guitar_port, mido.get_output_names, mido.open_output, {}
    else:
        label, match, names, open_port = GUITAR_REPLY, is_guitar_reply, mido.get_input_names, mido.open_input
        options = {"callback": receive}
    matches = [name for name in names() if match(name)]
    if len(matches) == 1:
        return open_port(matches[0], **options)
    if matches:
        raise ValueError(f"Found multiple {label} ports: {matches}. Keep one open.")
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        return open_port(label, virtual=True, client_name=label, **options)
    raise ValueError(f"Create a loopMIDI port named '{label}' and keep loopMIDI running.")


class MidiSink:
    def __init__(self, port, rate, filename=None):
        self.port = port
        self.rate = rate
        self.filename = filename
        self.file = mido.MidiFile(ticks_per_beat=1000) if filename else None
        self.last_tick = 0
        if self.file:
            self.track = self.file.add_track("MFP Guitar")
            self.track.append(mido.MetaMessage("set_tempo", tempo=1_000_000))

    def send(self, events):
        for event in events:
            msg = mido.Message(event.kind, note=event.note, velocity=event.velocity, channel=0)
            if self.port is not None:
                self.port.send(msg)
            if self.file:
                tick = round(1000 * event.sample / self.rate)
                self.track.append(msg.copy(time=tick - self.last_tick))
                self.last_tick = tick

    def close(self):
        if self.file:
            self.file.save(self.filename)


def track_blocks(blocks, tracker, sink, *, paced=False, bank=None):
    start = time.monotonic()
    taken = 0
    try:
        for block in blocks:
            if block is None:  # Input discontinuity. Never join audio across a gap.
                sink.send(tracker.reset())
                if bank is not None:
                    bank.gap()
                continue
            taken += len(block)
            if paced:
                time.sleep(max(0, start + taken / tracker.rate - time.monotonic()))
            if bank is None:
                sink.send(tracker.feed(block))
            else:
                for offset in range(0, len(block), tracker.hop):
                    hop = block[offset:offset + tracker.hop]
                    events = tracker.feed(hop)
                    bank.feed(hop, events, tracker.last_attack)
                    sink.send(events)
    finally:
        try:
            events = tracker.reset()
            if bank is not None:
                bank.feed([], events)
            sink.send(events)
        finally:
            sink.close()


def device_id(value):
    return int(value) if value and value.isdecimal() else value


class LiveInput:
    """PortAudio callback never waits for FFT, MIDI, disk I/O, or a slow consumer."""

    def __init__(self, rate, hop, device, channel, *, player=None, output_channels=2):
        import sounddevice as sd

        self.blocks = queue.Queue(maxsize=8)
        self.generation = 0
        self.channel = channel - 1
        self.player = player
        settings = dict(samplerate=rate, blocksize=hop, device=device, dtype="float32", latency="low")
        if player is None:
            self.stream = sd.InputStream(channels=channel, callback=self._callback, **settings)
        else:
            # ASIO and many USB interfaces require one full-duplex stream per device.
            self.stream = sd.Stream(channels=(channel, output_channels), callback=self._duplex_callback, **settings)

    def _duplex_callback(self, data, output, frames, timing, status):
        self._callback(data, frames, timing, status)
        output[:] = self.player.render(frames)[:, None]

    def _callback(self, data, frames, timing, status):
        if status.input_overflow or status.input_underflow:
            self.generation += 1
        try:
            self.blocks.put_nowait((self.generation, data[:, self.channel].copy()))
        except queue.Full:
            self.generation += 1

    def __iter__(self):
        current = self.generation
        while True:
            try:
                generation, samples = self.blocks.get(timeout=0.5)
            except queue.Empty:
                raise RuntimeError("Audio input stopped delivering samples. Check the interface and restart.")
            if current != self.generation:
                current = self.generation
                yield None
            if generation == current:
                yield samples


def wave_blocks(source, hop, channel):
    while True:
        data = source.read(hop, dtype="float32", always_2d=True)
        if len(data) == 0:
            return
        yield data[:, channel - 1]


def start_reply(stack, bank, tracker, args):
    import sounddevice as sd

    device = device_id(args.output_device)
    capture = sd.query_devices(device_id(args.device), "input") if args.mode == "live" else None
    if device is None and capture is not None and capture["max_output_channels"]:
        device = capture["index"]
    info = sd.query_devices(device, "output")
    duplex = capture is not None and capture["index"] == info["index"]
    rate = bank.rate if duplex else int(info["default_samplerate"])
    channels = min(2, info["max_output_channels"])
    player = GuitarPlayer(bank, rate, args.reply_gain_db)
    receiver = stack.enter_context(open_guitar_port(receive=player.receive))

    def playback(outdata, frames, timing, status):
        outdata[:] = player.render(frames)[:, None]

    audio = None
    if duplex:
        audio = LiveInput(rate, tracker.hop, info["index"], args.channel, player=player, output_channels=channels)
        stack.enter_context(audio.stream)
    else:
        stack.enter_context(sd.OutputStream(device=device, samplerate=rate, channels=channels,
                                           dtype="float32", latency="low", callback=playback))
    print(f"Reply: {receiver.name} -> {info['name']} ({rate} Hz, trim {args.reply_gain_db:+g} dB)", flush=True)
    return audio


@contextmanager
def dialogue_file(path, rate):
    import soundfile as sf

    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".wav", delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        with sf.SoundFile(pending, "w", rate, 1, format="WAV", subtype="PCM_24") as dest:
            yield dest
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def render_dialogue(args):
    """Render a known AI reply using the same capture and playback code as live MIDI."""
    import soundfile as sf

    path = Path(args.out).resolve()
    if path in (Path(args.wav).resolve(), Path(args.midi).resolve()):
        raise ValueError("Use a separate output WAV file.")
    midi = mido.MidiFile(args.midi)
    if midi.type == 2:
        raise ValueError("Use a type 0 or 1 MIDI performance.")
    with sf.SoundFile(args.wav) as source:
        if not 1 <= args.channel <= source.channels:
            raise ValueError(f"Choose an input channel between 1 and {source.channels}.")
        rate = source.samplerate
        tracker = GuitarTracker(rate, args.gate_db)
        bank = GuitarBank(rate)
        player = GuitarPlayer(bank, rate, args.reply_gain_db)
        with dialogue_file(path, rate) as dest:
            def call_blocks():
                for block in wave_blocks(source, tracker.hop, args.channel):
                    dest.write(block)
                    yield block

            track_blocks(call_blocks(), tracker, MidiSink(None, rate), bank=bank)
            if not bank.snapshot[0]:
                raise ValueError("No usable single guitar note was captured.")

            def write_frames(frames):
                while frames > 0:
                    count = min(1024, frames)
                    dest.write(player.render(count))
                    frames -= count

            write_frames(round(0.5 * rate))
            elapsed, written = 0.0, 0
            for message in midi:
                elapsed += message.time
                target = round(elapsed * rate)
                write_frames(target - written)
                written = target
                player.receive(message)
            for channel in range(16):
                player.receive(mido.Message("control_change", channel=channel, control=123, value=0))
            write_frames(round(0.03 * rate))
    print(f"Rendered guitar call and sampled-guitar reply to {path}.")


def run(args):
    with ExitStack() as stack:
        if args.channel < 1:
            raise ValueError("Input channels start at 1.")
        if args.mode == "replay":
            import soundfile as sf

            source = stack.enter_context(sf.SoundFile(args.wav))
            if args.channel > source.channels:
                raise ValueError(f"WAV has {source.channels} channel(s).")
            rate = source.samplerate
        else:
            rate = args.rate
        tracker = GuitarTracker(rate, args.gate_db)
        if args.no_port and not args.save_midi:
            raise ValueError("--no-port requires --save-midi FILE.mid.")
        port = None if args.no_port else stack.enter_context(open_guitar_port())
        bank = None
        audio = None
        if port is not None and not args.midi_only:
            import sounddevice as sd

            bank = GuitarBank(rate)
            try:
                audio = start_reply(stack, bank, tracker, args)
            except sd.PortAudioError as exc:
                raise ValueError(f"Cannot play the guitar reply. Check --output-device and the interface: {exc}") from exc
        sink = MidiSink(port, rate, args.save_midi)
        if args.mode == "live":
            import sounddevice as sd

            try:
                if audio is None:
                    audio = LiveInput(rate, tracker.hop, device_id(args.device), args.channel)
                    stack.enter_context(audio.stream)
            except sd.PortAudioError as exc:
                raise ValueError(f"Cannot start the guitar input. Check the device, channel and rate: {exc}") from exc
            blocks = iter(audio)
        else:
            blocks = wave_blocks(source, tracker.hop, args.channel)
        print(f"{args.mode}: {rate} Hz, input channel {args.channel}, MIDI -> "
              f"{port.name if port is not None else args.save_midi}", flush=True)
        track_blocks(blocks, tracker, sink, paced=args.mode == "replay" and port is not None, bank=bank)
        if bank is not None and args.mode == "replay":
            time.sleep(args.reply_wait)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("list", help="list PortAudio devices and MIDI ports")
    live = modes.add_parser("live", help="listen to one guitar DI channel")
    live.add_argument("--device", help="audio input device index or name (default: system input)")
    live.add_argument("--rate", type=int, choices=(44100, 48000), default=48000)
    replay = modes.add_parser("replay", help="send a WAV through the same streaming recognizer")
    replay.add_argument("wav")
    replay.add_argument("--reply-wait", type=float, default=15, help="seconds to listen for a reply after the WAV")
    render = modes.add_parser("render", help="combine a DI call WAV and an AI reply MIDI as one listening example")
    render.add_argument("wav")
    render.add_argument("midi")
    render.add_argument("--out", required=True, metavar="DIALOGUE.wav")
    for sub in (live, replay, render):
        sub.add_argument("--channel", type=int, default=1, help="1-based audio input channel")
        sub.add_argument("--gate-db", type=float, default=-58.0, help="RMS noise gate in dBFS")
        sub.add_argument("--reply-gain-db", type=float, default=0, help="trim relative to the guitar level (-36 to +18 dB)")
    for sub in (live, replay):
        sub.add_argument("--output-device", help="audio interface output index or name")
        sub.add_argument("--midi-only", action="store_true", help="only send recognized notes to an external MIDI setup")
        sub.add_argument("--save-midi", metavar="FILE.mid", help="write events at their emission times")
        sub.add_argument("--no-port", action="store_true", help="file output only (offline for WAV)")
    args = parser.parse_args()
    try:
        if args.mode == "list":
            import sounddevice as sd

            print(sd.query_devices())
            print("MIDI inputs:", mido.get_input_names())
            print("MIDI outputs:", mido.get_output_names())
        elif args.mode == "render":
            render_dialogue(args)
        else:
            if args.mode == "replay" and not 0 <= args.reply_wait <= 600:
                raise ValueError("--reply-wait must be between 0 and 600 seconds.")
            run(args)
    except KeyboardInterrupt:
        return
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
