import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import mido
import numpy as np

from evaluate_guitar import Note, score
from guitar_midi import LiveInput, MidiSink, track_blocks, wave_blocks
from guitar_port import is_guitar_port, response_outputs
from guitar_tracker import GuitarTracker


def pluck(note, rate, seconds=0.18, gain=0.25, vibrato=0.0):
    t = np.arange(round(seconds * rate)) / rate
    hz = 440 * 2 ** ((note - 69 + vibrato * np.sin(2 * np.pi * 5 * t)) / 12)
    phase = 2 * np.pi * np.cumsum(hz) / rate
    tone = 0.45 * np.sin(phase) + 0.8 * np.sin(2 * phase) + 0.3 * np.sin(3 * phase)
    return gain * np.minimum(1, t / 0.003) * np.exp(-3.5 * t) * tone


def events_for(audio, rate, size):
    t = GuitarTracker(rate)
    out = []
    for i in range(0, len(audio), size):
        out.extend(t.feed(audio[i:i + size]))
    out.extend(t.reset())
    return out


class GuitarTests(unittest.TestCase):
    def test_full_range_at_both_rates_and_emission_latency(self):
        for rate in (44100, 48000):
            for note in range(40, 89):
                with self.subTest(rate=rate, note=note):
                    events = events_for(pluck(note, rate), rate, 173)
                    self.assertEqual([(e.kind, e.note) for e in events], [("note_on", note), ("note_off", note)])
                    self.assertLessEqual(events[0].sample / rate, 0.08)
                    self.assertEqual(events[1].sample, round(0.18 * rate))

    def test_vibrato_dynamics_repeated_attack_fast_changes_and_block_partition(self):
        rate = 48000
        x = np.concatenate([pluck(40, rate, 0.4, 0.08, 0.24), pluck(40, rate, 0.15, 0.45),
                            pluck(45, rate, 0.09), pluck(52, rate, 0.10), np.zeros(rate // 6)])
        events = events_for(x, rate, 71)
        self.assertEqual(events, events_for(x, rate, 8192))
        ons = [e for e in events if e.kind == "note_on"]
        self.assertEqual([e.note for e in ons], [40, 40, 45, 52])
        self.assertLess(ons[0].velocity, ons[1].velocity)
        self.assertEqual([e.kind for e in events], ["note_on", "note_off"] * 4)
        self.assertLess(events[-1].sample, len(x))

    def test_silence_noise_and_reset(self):
        t = GuitarTracker(44100)
        self.assertEqual(t.feed(np.zeros(60 * t.rate)), [])
        rng = np.random.default_rng(12)
        self.assertEqual(t.feed(rng.normal(0, 0.00015, t.rate)), [])
        self.assertEqual(t.feed(pluck(45, t.rate))[0].note, 45)
        self.assertEqual(t.reset()[0].kind, "note_off")
        self.assertEqual(t.reset(), [])
        self.assertEqual(t.feed(np.zeros(3701)), [])

    def test_unpitched_mute_releases_and_equal_replucks_retrigger(self):
        rate = 48000
        noise = np.random.default_rng(9).normal(0, 0.02, rate // 3)
        t = GuitarTracker(rate)
        t.feed(pluck(52, rate))
        self.assertEqual([e.kind for e in t.feed(noise)], ["note_off"])
        self.assertEqual(t.reset(), [])
        x = np.tile(pluck(52, rate, seconds=0.12), 2)
        self.assertEqual([e.note for e in events_for(x, rate, 71) if e.kind == "note_on"], [52, 52])

    def test_long_decaying_string_does_not_retrigger_at_the_release_gate(self):
        rate = 48000
        time = np.arange(4 * rate) / rate
        ring = 0.24 * np.sin(2 * np.pi * 196 * time) * np.exp(-1.65 * time)
        events = events_for(ring, rate, 240)
        self.assertEqual([(e.kind, e.note) for e in events], [("note_on", 55), ("note_off", 55)])

    def test_live_callback_channel_and_overrun(self):
        with patch.dict("sys.modules", {"sounddevice": Mock()}):
            source = LiveInput(48000, 240, "test", 2)
        status = Mock(input_overflow=False, input_underflow=False)
        channels = np.column_stack((np.zeros(240), np.ones(240)))
        source._callback(channels, 240, None, status)
        blocks = iter(source)
        np.testing.assert_array_equal(next(blocks), np.ones(240))
        for _ in range(9):
            source._callback(channels, 240, None, status)
        self.assertIsNone(next(blocks))
        # A sample from before the drop has just been removed from the queue.
        channels[:, 1] = 0.2
        source._callback(channels, 240, None, status)
        np.testing.assert_allclose(next(blocks), 0.2)

    def test_file_and_midi_port_agree_and_disconnect_flushes(self):
        class Port:
            def __init__(self):
                self.messages = []

            def send(self, msg):
                self.messages.append(msg)

        t = GuitarTracker(48000)
        port = Port()
        def lost_input():
            yield pluck(59, t.rate)
            yield None  # PortAudio reported a gap.
            yield pluck(64, t.rate)
            raise OSError("device disconnected")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "notes.mid"
            with self.assertRaisesRegex(OSError, "disconnected"):
                track_blocks(lost_input(), t, MidiSink(port, t.rate, out))
            saved = [m.copy(time=0) for m in mido.MidiFile(out) if not m.is_meta]
            self.assertEqual(saved, port.messages)
        self.assertEqual([(m.type, m.channel, m.note) for m in saved],
                         [("note_on", 0, 59), ("note_off", 0, 59), ("note_on", 0, 64), ("note_off", 0, 64)])

    def test_selected_wav_channel_only(self):
        try:
            import soundfile as sf
        except ImportError:
            self.skipTest("WAV replay requires the optional guitar dependencies")
        f = io.BytesIO()
        sf.write(f, np.column_stack((pluck(48, 48000), pluck(76, 48000))), 48000, format="WAV")
        f.seek(0)
        with sf.SoundFile(f) as src:
            x = np.concatenate(list(wave_blocks(src, 321, 2)))
        self.assertEqual([e.note for e in events_for(x, 48000, 240) if e.kind == "note_on"], [76])

    def test_ports_and_one_to_one_scoring(self):
        for name in ("MFP Guitar", "MFP Guitar 2", "MFP Guitar:MFP Guitar 128:0", "IAC Driver MFP Guitar"):
            self.assertTrue(is_guitar_port(name))
        self.assertEqual(response_outputs(["MFP Guitar 2", "MFP Guitar Synth", "GS"]),
                         ["MFP Guitar Synth", "GS"])
        ref = [Note(1.0, 1.1, 50), Note(1.12, 1.2, 50), Note(1.5, 1.6, 52)]
        result = score(ref, [Note(1.03, 1.3, 50), Note(1.52, 1.7, 64)])
        self.assertEqual((result["matched"], result["merged_repeats"], result["octave_errors"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
