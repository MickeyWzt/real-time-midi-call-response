"""Play generated notes with short, in-memory samples of the performer's last guitar phrase."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Pluck:
    pitch: int
    start: int
    audio: np.ndarray
    level: float
    loop_start: int
    loop_end: int


class GuitarBank:
    """One capture writer. The audio callback reads an immutable snapshot."""

    def __init__(self, rate):
        self.rate = rate
        self.history = np.zeros(rate, np.float32)
        self.position = 0
        self.gap()

    def gap(self):
        self.snapshot = ((), 0.0)
        self.active = None
        self.previewed = False
        self.last_end = None
        self.valid_from = self.position

    def _onset(self, sample, attack):
        if attack is not None and 0 <= sample - attack <= self.rate * 0.065:
            return max(self.valid_from, attack)
        return max(self.valid_from, sample - round(self.rate * 0.030))

    def feed(self, block, events, attack=None):
        """Called in hop-sized pieces, with the same absolute sample clock as the tracker."""
        end = self.position + len(block)
        idx = self.position % self.rate
        first = min(len(block), self.rate - idx)
        self.history[idx:idx + first] = block[:first]
        self.history[:len(block) - first] = block[first:]
        self.position = end
        if not np.isfinite(block).all():
            self.gap()
            return
        for i, event in enumerate(events):
            if event.kind == "note_off":
                stop = event.sample
                if i + 1 < len(events) and events[i + 1].kind == "note_on":
                    stop = self._onset(events[i + 1].sample, attack)
                self._store(stop)
                self.last_end = stop
                self.active = None
            else:
                start = self._onset(event.sample, attack)
                if self.last_end is not None and start - self.last_end > self.rate * 0.65:
                    self.snapshot = ((), 0.0)
                self.active = (event.note, start)
                self.previewed = False
        if self.active:
            age = end - self.active[1]
            if age >= self.rate * 0.75:
                self._store(end)
                self.active = None
            elif not self.previewed and age >= self.rate * 0.10:
                self._store(end)
                self.previewed = True

    def _store(self, end):
        if self.active is None:
            return
        pitch, start = self.active
        length = min(end, self.position) - start
        period = self.rate / (440 * 2 ** ((pitch - 69) / 12))
        if length < max(0.035 * self.rate, 3.2 * period) or self.position - start > len(self.history):
            return
        idx = start % len(self.history)
        if idx + length <= len(self.history):
            data = self.history[idx:idx + length].copy()
        else:
            data = np.concatenate((self.history[idx:], self.history[:idx + length - len(self.history)]))
        data -= data.mean()
        # End the sustain loop on two rising zero crossings several periods apart.
        crossings = np.flatnonzero((data[:-1] <= 0) & (data[1:] > 0)) + 1
        # Some notes end with a string mute or silence. Use the ringing part for the loop.
        hop = max(1, self.rate // 200)
        rms = np.sqrt(np.mean(data[:len(data) // hop * hop].reshape(-1, hop) ** 2, axis=1))
        ringing = np.flatnonzero(rms >= max(float(rms.max()) * 0.12, 1e-5))
        if not len(ringing):
            return
        last = min(len(data) - 1, int((ringing[-1] + 0.7) * hop))
        ends = crossings[(crossings <= last) & (crossings >= 2.5 * period)]
        if not len(ends):
            return
        loop_end = int(ends[-1])
        starts = crossings[crossings < loop_end - 0.7 * period]
        if not len(starts):
            return
        periods = min(5, max(1, int(loop_end * 0.65 / period)))
        loop_start = int(starts[np.argmin(np.abs(starts - (loop_end - periods * period)))])
        level = float(np.sqrt(np.mean(data[:min(last + 1, round(self.rate * 0.18))] ** 2)))
        if level < 1e-5:
            return
        pluck = Pluck(pitch, start, data, level, loop_start, loop_end)
        previous, _ = self.snapshot
        recent = (*(item for item in previous if item.start != start), pluck)[-24:]
        reference = float(np.median([item.level for item in recent[-8:]]))
        self.snapshot = (recent, reference)


class _Voice:
    def __init__(self, sample, step, gain, key, rate):
        self.sample = sample
        self.step = step
        self.gain = gain
        self.key = key
        self.rate = rate
        self.age = 0
        self.release_age = None

    def render(self, output):
        s = self.sample
        frames = len(output)
        t = np.arange(frames) + self.age
        pos = t * self.step
        wrapped = np.where(pos < s.loop_end, pos,
                           s.loop_start + (pos - s.loop_end) % (s.loop_end - s.loop_start))
        i = wrapped.astype(np.intp)
        signal = s.audio[i] + (wrapped - i) * (s.audio[i + 1] - s.audio[i])
        envelope = np.minimum(1, t / (0.002 * self.rate))
        envelope *= np.exp(-np.maximum(0, t - s.loop_end / self.step) / (0.62 * self.rate))
        if self.release_age is not None:
            envelope *= np.clip(1 - (t - self.release_age) / (0.024 * self.rate), 0, 1)
        output += self.gain * signal * envelope
        self.age += frames
        return self.age < self.rate * 8 and (self.release_age is None
                or self.age < self.release_age + self.rate * 0.024)


class GuitarPlayer:
    """MIDI callbacks enqueue events. Only the audio thread owns sounding voices."""

    def __init__(self, bank, output_rate, gain_db=0):
        if not math.isfinite(gain_db) or not -36 <= gain_db <= 18:
            raise ValueError("Reply gain must be between -36 and +18 dB.")
        self.bank = bank
        self.rate = output_rate
        self.trim = 10 ** (gain_db / 20)
        self.pending = deque()
        self.voices = []

    def receive(self, msg):
        if getattr(msg, "channel", 9) == 9:
            return
        if msg.type in ("note_on", "note_off") or (msg.type == "control_change" and msg.control in (120, 123)):
            self.pending.append(msg)

    def _event(self, msg):
        if msg.type == "control_change":
            for voice in self.voices:
                if voice.key[0] == msg.channel and voice.release_age is None:
                    voice.release_age = voice.age
            return
        key = (msg.channel, msg.note)
        for voice in self.voices:
            if voice.key == key and voice.release_age is None:
                voice.release_age = voice.age
        if msg.type != "note_on" or not msg.velocity:
            return
        samples, reference = self.bank.snapshot
        if not samples:
            return
        sample = min(reversed(samples), key=lambda item: abs(item.pitch - msg.note))
        step = self.bank.rate / self.rate * 2 ** ((msg.note - sample.pitch) / 12)
        # Keep expressive accents around the level of the last played phrase.
        accent = 10 ** (np.clip((msg.velocity - 80) * 0.055, -4, 3) / 20)
        gain = self.trim * reference / sample.level * accent
        self.voices = self.voices[-7:] + [_Voice(sample, step, gain, key, self.rate)]

    def render(self, frames):
        while self.pending:
            self._event(self.pending.popleft())
        output = np.zeros(frames, np.float32)
        self.voices = [voice for voice in self.voices if voice.render(output)]
        # A sample-wise soft knee leaves normal levels linear and bounds overloads.
        hot = np.abs(output) > 0.82
        output[hot] = np.sign(output[hot]) * (0.82 + 0.12 * np.tanh((np.abs(output[hot]) - 0.82) / 0.12))
        return output
