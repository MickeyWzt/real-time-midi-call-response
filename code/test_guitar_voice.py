import math
import unittest
from unittest.mock import Mock, patch

import mido
import numpy as np

from guitar_midi import LiveInput, MidiSink, track_blocks
from guitar_port import guitar_reply_port, is_guitar_reply, response_outputs
from guitar_tracker import GuitarTracker
from guitar_voice import GuitarBank, GuitarPlayer


def sampled_string(gain=0.12, harmonic=0.18):
    rate = 44100
    t = np.arange(round(0.40 * rate)) / rate
    a = 2 * np.pi * 220 * t
    audio = gain * (np.sin(a) + harmonic * np.sin(2 * a) + 0.16 * np.sin(3 * a))
    audio *= np.minimum(1, t / 0.004) * np.exp(-2.5 * t)
    bank = GuitarBank(rate)
    tracker = GuitarTracker(rate)
    track_blocks([audio, np.zeros(rate // 5)], tracker, MidiSink(None, rate), bank=bank)
    return bank


def render_note(bank, gain_db=0, rate=44100, pitch=64):
    player = GuitarPlayer(bank, rate, gain_db)
    player.receive(mido.Message("note_on", note=pitch, velocity=80))
    return player.render(round(0.18 * rate))


def rms(signal):
    return np.sqrt(np.mean(signal ** 2))


class GuitarVoiceTests(unittest.TestCase):
    def test_transposed_fundamental_and_pickup_harmonics_at_other_output_rate(self):
        rate = 48000
        for harmonic in (0.18, 0.82):
            bank = sampled_string(harmonic=harmonic)
            self.assertEqual([s.pitch for s in bank.snapshot[0]], [57])
            audio = render_note(bank, rate=rate)[round(0.015 * rate):]
            spectrum = abs(np.fft.rfft(audio * np.hanning(len(audio)), n=65536))
            frequencies = np.fft.rfftfreq(65536, 1 / rate)
            hz = 440 * 2 ** ((64 - 69) / 12)
            self.assertLess(abs(frequencies[np.argmax(spectrum)] - hz), 1.2)
            fundamental, second = [max(spectrum[abs(frequencies - h * hz) < 3]) for h in (1, 2)]
            self.assertAlmostEqual(second / fundamental, harmonic, delta=0.035)

    def test_capture_gain_and_response_trim_are_independent_and_clip_safe(self):
        soft = sampled_string(0.04)
        loud = sampled_string(0.16)
        self.assertAlmostEqual(rms(render_note(loud)) / rms(render_note(soft)), 4, places=3)
        neutral = render_note(loud)
        self.assertAlmostEqual(20 * math.log10(rms(render_note(loud, -6)) / rms(neutral)), -6, places=3)
        self.assertAlmostEqual(20 * math.log10(rms(render_note(loud, 6)) / rms(neutral)), 6, places=3)
        self.assertLessEqual(max(abs(render_note(sampled_string(0.85), 18))), 0.941)
        with self.assertRaises(ValueError):
            GuitarPlayer(soft, 48000, float("nan"))

    def test_empty_bank_sustain_release_drum_isolation_and_panic(self):
        bank = sampled_string()
        player = GuitarPlayer(bank, 44100)
        on = mido.Message("note_on", note=62, velocity=76)
        player.receive(on.copy(channel=9))
        self.assertFalse(player.render(1000).any())
        player.receive(on)
        ring = player.render(44100)
        self.assertGreater(rms(ring[-4410:]), 0.001)
        player.receive(on.copy(velocity=0))
        release = player.render(2400)
        self.assertFalse(release[-500:].any())
        player.receive(on)
        player.render(512)
        player.receive(mido.Message("control_change", control=120, value=0))
        self.assertFalse(player.render(2400)[-500:].any())
        bank.gap()
        player.receive(on)
        self.assertFalse(player.render(1024).any())

    def test_distinct_midi_ports_without_echo(self):
        ports = ["MFP Guitar 1", "MFP Guitar Reply:MFP Guitar Reply 129:0", "Stage synth"]
        self.assertEqual(response_outputs(ports), ["Stage synth"])
        self.assertEqual(guitar_reply_port(ports), ports[1])
        self.assertIsNone(guitar_reply_port(ports + ["IAC Driver MFP Guitar Reply"]))
        self.assertFalse(is_guitar_reply("MFP Guitar Reply Synth"))

    def test_shared_interface_captures_selected_channel_and_only_plays_the_reply(self):
        fake = Mock()
        player = GuitarPlayer(sampled_string(), 44100)
        with patch.dict("sys.modules", {"sounddevice": fake}):
            device = LiveInput(44100, 221, 4, 2, player=player)
        self.assertEqual(fake.Stream.call_args.kwargs["channels"], (2, 2))
        fake.InputStream.assert_not_called()
        dry = np.column_stack((np.zeros(221), np.full(221, 0.2)))
        out = np.ones((221, 2), np.float32)
        status = Mock(input_overflow=False, input_underflow=False)
        device._duplex_callback(dry, out, 221, None, status)
        self.assertFalse(out.any())
        np.testing.assert_allclose(next(iter(device)), 0.2)
        player.receive(mido.Message("note_on", note=64, velocity=86))
        device._duplex_callback(dry, out, 221, None, status)
        self.assertGreater(rms(out), 0.001)
        np.testing.assert_array_equal(out[:, 0], out[:, 1])
