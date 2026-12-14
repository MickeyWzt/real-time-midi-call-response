"""Causal, monophonic DI guitar tracker. Event times are sample counts at emission."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class NoteEvent:
    sample: int
    kind: str
    note: int
    velocity: int = 0
    channel: int = 0
    attack: int | None = None
    audio_frames: int | None = None


class GuitarTracker:
    def __init__(self, rate: int, gate_db: float = -58.0, *, preserve_contours=False):
        if rate not in (22050, 44100, 48000):
            raise ValueError("Use a 22050, 44100 or 48000 Hz recording.")
        if not -90 <= gate_db <= -15:
            raise ValueError("Gate must be between -90 and -15 dBFS.")
        self.rate = rate
        self.hop = round(rate * 0.005)
        self.gate = 10 ** (gate_db / 20)
        self.preserve_contours = preserve_contours
        self.trajectory = deque(maxlen=14)
        self.frame = np.zeros(round(rate * 0.046), dtype=np.float64)
        self.sample = 0
        self.pending = np.empty(0)
        self.active = None
        self._clear()

    def _clear(self):
        self.trajectory.clear()
        self.connected = False
        self.frame.fill(0)
        self.levels = deque(maxlen=10)
        self.highs = deque(maxlen=10)
        self.last_sample = 0.0
        self.attack = None
        self.last_attack = -self.rate
        self.note_start = -1
        self.peak = 0.0
        self.quiet = 0
        self.unvoiced = 0
        self.candidate = None
        self.votes = 0

    def _off(self):
        if self.active is None:
            return []
        event = NoteEvent(self.sample, "note_off", self.active)
        self.active = None
        return [event]

    def reset(self):
        """Flush at the last real sample, discarding partial frames across discontinuities."""
        self.sample += len(self.pending)
        self.pending = np.empty(0)
        events = self._off()
        self._clear()
        return events

    def feed(self, samples):
        block = np.asarray(samples, dtype=np.float64)
        if block.ndim != 1:
            raise ValueError("Select one DI input channel before tracking.")
        block = np.concatenate((self.pending, block))
        end = len(block) - len(block) % self.hop
        events = []
        for start in range(0, end, self.hop):
            self.sample += self.hop
            events.extend(self._step(block[start:start + self.hop]))
        self.pending = block[end:].copy()
        return events

    def _pitch(self, frame):
        # Fixed comparison length keeps long lags from looking better merely
        # because they contain fewer pairs. Anchor at the newest sample.
        x = frame[::-1]
        max_lag = min(int(self.rate / 66), len(x) // 2)
        width = len(x) - max_lag
        fft_size = 1 << (len(x) + width - 2).bit_length()
        corr = np.fft.irfft(np.fft.rfft(x, fft_size) *
                            np.fft.rfft(x[:width], fft_size).conj(), fft_size)[:max_lag + 1]
        power = np.concatenate(([0.0], np.cumsum(x * x)))
        diff = np.maximum(0, power[width] + power[width:] - power[:max_lag + 1] - 2 * corr)
        curve = np.ones(max_lag + 1)
        curve[1:] = diff[1:] * np.arange(1, max_lag + 1) / np.maximum(np.cumsum(diff[1:]), 1e-14)
        valleys = np.flatnonzero((curve[1:-1] <= curve[:-2]) & (curve[1:-1] < curve[2:])) + 1
        valleys = valleys[valleys >= int(self.rate / 2200)]
        if not len(valleys):
            return None
        good = valleys[curve[valleys] < 0.16]
        lag = good[0] if len(good) else valleys[np.argmin(curve[valleys])]
        if curve[lag] > 0.25:
            return None
        left, middle, right = curve[lag - 1:lag + 2]
        offset = 0.5 * (left - right) / max(1e-12, left + right - 2 * middle)
        return 69 + 12 * math.log2(self.rate / ((lag + offset) * 440))

    def _step(self, block):
        if not np.isfinite(block).all():
            events = self._off()
            self._clear()
            return events
        self.frame[:-self.hop] = self.frame[self.hop:]
        self.frame[-self.hop:] = block
        level = np.sqrt(np.mean(block * block))
        slope = np.diff(block, prepend=self.last_sample)
        high = np.sqrt(np.mean(slope * slope))
        self.last_sample = block[-1]
        # Two-hop energies reduce the level ripple of a low E string.
        env = (level + self.levels[-1]) / 2 if self.levels else level
        treble = (high + self.highs[-1]) / 2 if self.highs else high
        new_attack = self.attack is None and level >= self.gate * 1.4
        if (len(self.levels) >= 7 and self.sample - self.last_attack >= 0.065 * self.rate
                and level >= self.gate * 2):
            past = list(self.levels)[-7:-2]
            past_high = list(self.highs)[-7:-2]
            rise = env > max(self.gate, np.mean(past)) * 1.70
            bright = treble > max(self.gate * 0.18, np.mean(past_high)) * 3.0
            likely_pick = rise or (bright and env > np.mean(past) * 1.12)
            # A quiet scrape can open the gate just before the pluck.
            # Avoid declaring the loud plateau of that same attack a re-pick
            # as soon as the refractory period expires.
            if (self.preserve_contours and self.active is not None
                    and self.sample-self.last_attack < .095*self.rate
                    and env < 1.15*max(list(self.levels)[-3:])
                    and treble < 1.3*max(list(self.highs)[-3:])):
                likely_pick = False
            new_attack |= likely_pick
        self.levels.append(level)
        self.highs.append(high)
        if new_attack:
            self.trajectory.clear()
            self.connected = False
            self.attack = self.sample - self.hop
            self.last_attack = self.attack
            self.peak = level
            self.candidate = None
            self.votes = 0
        self.peak = max(self.peak, env)
        # Close below the absolute opening threshold. A peak-relative close
        # above that threshold would immediately retrigger a still-ringing string.
        self.quiet = self.quiet + 1 if env < self.gate else 0
        if self.quiet >= 3 and self.attack is not None:
            events = self._off()
            self._clear()
            return events
        if self.attack is None or self.quiet or self.sample - self.attack < 0.025 * self.rate:
            return []
        age = self.sample - self.attack
        pitch = self._pitch(self.frame[-min(age, len(self.frame)):])
        if pitch is None or not 39.5 <= pitch < 88.5:
            self.candidate, self.votes = None, 0
            self.unvoiced += 1
            if self.unvoiced >= 4:
                self.trajectory.clear()
                self.connected = False
            if self.unvoiced >= 12:
                return self._off()
            return []
        self.unvoiced = 0
        if self.preserve_contours:
            if self.trajectory and abs(pitch-self.trajectory[-1]) > .5:
                self.trajectory.clear()
                self.connected = False
            self.trajectory.append(pitch)
            if self.active is not None and self.attack <= self.note_start:
                # Keep connected sub-semitone movement in the original
                # pluck. A fresh attack still starts a new MIDI event.
                if len(self.trajectory) >= 5 and abs(pitch-self.active) >= .55:
                    direction = 1 if pitch > self.active else -1
                    passed = sum(.08 < (f-self.active)*direction < .57 for f in self.trajectory)
                    if passed >= 3:
                        self.connected = True
                if self.connected:
                    return []
        note = int(round(pitch))
        if self.active is not None and abs(pitch - self.active) < 0.66:
            note = self.active
        if note == self.candidate:
            self.votes += 1
        else:
            self.candidate, self.votes = note, 1
        new_pluck = self.active is None or self.attack > self.note_start
        needed = 2
        if not new_pluck:
            if note == self.active:
                return []
            # Releasing a fret can shift the estimate on a dying string. A
            # hammer-on can also lack a pick attack, but has sustained energy.
            octave = abs(note - self.active) == 12
            if env < self.peak * (0.32 if octave else 0.09):
                return []
            needed = 5 if octave else 3
        if self.votes < needed:
            return []
        events = self._off()
        attack_level = self.peak if age < self.rate * 0.07 else env
        velocity = int(np.clip(round(110 + 33 * math.log10(max(attack_level, 1e-8))), 1, 127))
        self.active = note
        self.note_start = self.sample
        events.append(NoteEvent(self.sample, "note_on", note, velocity))
        return events
