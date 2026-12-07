"""Stream a clean guitar DI channel or WAV into the MFP Guitar MIDI input."""

import argparse
from contextlib import ExitStack
import queue
import sys
import time

import mido

from guitar_port import GUITAR_PORT, is_guitar_port
from guitar_tracker import GuitarTracker


def open_guitar_port():
    matches = [name for name in mido.get_output_names() if is_guitar_port(name)]
    if len(matches) == 1:
        return mido.open_output(matches[0])
    if matches:
        raise ValueError(f"Found multiple guitar ports: {matches}. Keep one MFP Guitar port open.")
    if sys.platform.startswith("linux") or sys.platform == "darwin":
        return mido.open_output(GUITAR_PORT, virtual=True, client_name=GUITAR_PORT)
    raise ValueError("Create a loopMIDI port named 'MFP Guitar' and keep loopMIDI running.")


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


def track_blocks(blocks, tracker, sink, *, paced=False):
    start = time.monotonic()
    taken = 0
    try:
        for block in blocks:
            if block is None:  # Input discontinuity. Never join audio across a gap.
                sink.send(tracker.reset())
                continue
            taken += len(block)
            if paced:
                time.sleep(max(0, start + taken / tracker.rate - time.monotonic()))
            sink.send(tracker.feed(block))
    finally:
        try:
            sink.send(tracker.reset())
        finally:
            sink.close()


def device_id(value):
    return int(value) if value and value.isdecimal() else value


class LiveInput:
    """PortAudio callback never waits for FFT, MIDI, disk I/O, or a slow consumer."""

    def __init__(self, rate, hop, device, channel):
        import sounddevice as sd

        self.blocks = queue.Queue(maxsize=8)
        self.generation = 0
        self.channel = channel - 1
        self.stream = sd.InputStream(
            samplerate=rate, blocksize=hop, device=device, channels=channel, dtype="float32",
            callback=self._callback, latency="low",
        )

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
        sink = MidiSink(port, rate, args.save_midi)
        if args.mode == "live":
            import sounddevice as sd

            try:
                audio = LiveInput(rate, tracker.hop, device_id(args.device), args.channel)
                stack.enter_context(audio.stream)
            except sd.PortAudioError as exc:
                raise ValueError(f"Cannot start the guitar input. Check the device, channel and rate: {exc}") from exc
            blocks = iter(audio)
        else:
            blocks = wave_blocks(source, tracker.hop, args.channel)
        print(f"{args.mode}: {rate} Hz, input channel {args.channel}, MIDI -> "
              f"{port.name if port is not None else args.save_midi}", flush=True)
        track_blocks(blocks, tracker, sink, paced=args.mode == "replay" and port is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("list", help="list PortAudio devices and MIDI ports")
    live = modes.add_parser("live", help="listen to one guitar DI channel")
    live.add_argument("--device", help="audio input device index or name (default: system input)")
    live.add_argument("--rate", type=int, choices=(44100, 48000), default=48000)
    replay = modes.add_parser("replay", help="send a WAV through the same streaming recognizer")
    replay.add_argument("wav")
    for sub in (live, replay):
        sub.add_argument("--channel", type=int, default=1, help="1-based audio input channel")
        sub.add_argument("--gate-db", type=float, default=-58.0, help="RMS noise gate in dBFS")
        sub.add_argument("--save-midi", metavar="FILE.mid", help="write events at their emission times")
        sub.add_argument("--no-port", action="store_true", help="file output only (offline for WAV)")
    args = parser.parse_args()
    try:
        if args.mode == "list":
            import sounddevice as sd

            print(sd.query_devices())
            print("MIDI inputs:", mido.get_input_names())
            print("MIDI outputs:", mido.get_output_names())
        else:
            run(args)
    except KeyboardInterrupt:
        return
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
