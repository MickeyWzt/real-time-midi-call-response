"""Short-window, causal recognition of standard-tuning guitar voicings."""
from collections import deque
from dataclasses import replace
from functools import lru_cache
import math

import numpy as np

from guitar_shapes import shapes
from guitar_tracker import GuitarTracker, NoteEvent


@lru_cache(maxsize=1)
def _templates():
    library = tuple(sorted(shapes(), key=lambda g: g.position))
    mask = np.zeros((len(library), 49))
    for row, grip in zip(mask, library):
        row[np.array(grip.pitches) - 40] = 1
    count = mask.sum(axis=1)
    degrees = np.array([len({n % 12 for n in g.pitches}) for g in library])
    bass = np.array([g.pitches[0]-40 for g in library])
    return library, mask, count, degrees, bass


def _peaks(x, rate):
    size = 1 << (3 * len(x) - 1).bit_length()
    mag = abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), size))
    bins = np.flatnonzero((mag[1:-1] >= mag[:-2]) & (mag[1:-1] > mag[2:])) + 1
    bins = bins[(bins > 76*size/rate) & (bins < 2700*size/rate)]
    if not len(bins):
        return None
    bins = bins[mag[bins] > mag[bins].max() * 0.038]
    if len(bins) < 3 or len(bins) > 90:
        return None
    a, b, c = mag[bins-1], mag[bins], mag[bins+1]
    hz = (bins + 0.5*(c-a)/(2*b-a-c)) * rate / size
    return hz, (b/b.max()) ** 0.75


F0 = 440 * 2**((np.arange(40, 89)-69)/12)


def identify(x, rate):
    peaks = _peaks(x, rate)
    if peaks is None:
        return None
    hz, level = peaks
    # Test whether a single string accounts for the spectrum before crediting
    # its octave, fifth and major third overtones as independent strings.
    partial = np.rint(hz / F0[:, None])
    delta = abs(hz - partial * F0[:, None])
    match = np.exp(-0.5 * (delta / np.maximum(2.8, hz*0.016))**2)
    h = np.array([(match * level * (partial == j)).max(axis=1) for j in range(1, 6)])
    # A high major triad can fit harmonics 4:5:6 of an absent low note.
    # Require energy at the proposed fundamental or its first overtone.
    energy = ((delta < np.maximum(3, hz*.025)) * level**2).sum(axis=1)
    if np.any((energy > .965 * sum(level**2)) & (np.maximum(h[0], h[1]) > .20)):
        return None
    support = h[0] + 0.55*h[1] + 0.35*h[2] + 0.18*h[3] + 0.12*h[4]
    salience = support * np.minimum(1, (h[0]+0.045*h[1]+0.055*h[2]) / 0.25)
    # Downweight peaks that coincide with lower strings' strong partials.
    for offset, weight in ((12, 0.63), (19, 0.73), (24, 0.74), (28, 0.74)):
        salience[offset:] *= 1 - weight * np.minimum(1, salience[:-offset] / 0.6)
    library, mask, count, degrees, bass = _templates()
    # einsum avoids invoking a multithreaded BLAS pool in the live capture loop.
    score = np.einsum("ij,j->i", mask, salience) / count**0.415
    score *= np.where(degrees == 4, 0.96, np.where(degrees == 2, 0.87, 1))
    score *= np.where(h[0, bass] < .05, .91, 1)
    grip = library[int(score.argmax())]
    voiced = [salience[p-40] for p in grip.pitches]
    if (sum(a > max(voiced)*0.09 for a in voiced) < 3 or
            sum(voiced) < 0.32 * salience.sum()):
        return None
    return grip


def _upstroke(audio, rate, grip):
    # Estimate which edge of the grip sounded first. Comparing to the later
    # sustain reduces bias from pickup colour and unequal string levels.
    x = np.asarray(audio)
    low, high = grip.pitches[0], grip.pitches[-1]
    freqs = F0[[low-40, high-40]]
    def strengths(segment):
        phase = np.outer(freqs, np.arange(len(segment))) * (2j*np.pi/rate)
        return abs(np.exp(phase) @ (segment * np.hanning(len(segment)))) / len(segment)
    # On open grips an upper string can be much quieter in the sustain
    # than at the pick. Inspect the first contact before trusting the two
    # outer notes of a possibly incomplete voicing.
    if low <= 52:
        first = x[:round(.015*rate)]
        energy = abs(np.fft.rfft(first*np.hanning(len(first)),round(rate/4)))
        bass = np.linalg.norm(energy[18:48])    # 72..192 Hz
        treble = np.linalg.norm(energy[54:113])  # 216..452 Hz
        if treble > 3*bass:
            return True
        if treble < 2.15*bass:
            return False
    early = strengths(x[:round(.046*rate)])
    late = strengths(x[-round(.080*rate):])
    lo, hi = early / np.maximum(late, 1e-6)
    return hi > max(0.35, 1.6*lo)


class PerformanceTracker:
    """Keep tentative single notes private until a stroke can be identified.

    Channel 0 is a picked line. Channels 1..6 identify guitar strings. All
    strings of a stroke share an emission time, in estimated stroke order.
    """
    def __init__(self, rate, gate_db=-58.0):
        self.lead = GuitarTracker(rate, gate_db, preserve_contours=True)
        self.rate, self.hop = rate, self.lead.hop
        self.gate = self.lead.gate
        self.sample = 0
        self.pending = np.empty(0)
        _templates()
        self._clear()

    def _clear(self):
        self.notes = ()
        self.strumming = False
        self.attack = None
        self.last_attack = -self.rate
        self.previous = 0
        self.envelope = deque(maxlen=11)
        self.brightness = deque(maxlen=11)
        self.frames = deque()
        self.peak = self.quiet = self.silent = 0

    # The oldest hop is committed after the whole pick stroke is available.
    # A constant delay preserves the rhythm of both short and long strokes.
    LOOKAHEAD = 66

    def _off(self):
        events = [NoteEvent(self.sample, "note_off", n, channel=c) for c, n in self.notes]
        self.notes = ()
        return events

    def reset(self):
        self.sample += len(self.pending)
        self.pending = np.empty(0)
        self.lead.reset()
        result = self._off()
        self._clear()
        return result

    def finish(self):
        """Drain a finite file. Live gaps use reset and discard pending audio."""
        result = self.feed(np.zeros((self.LOOKAHEAD+4)*self.hop))
        return result + self.reset()

    def feed(self, samples):
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError("Select one DI input channel before tracking.")
        data = np.concatenate((self.pending, x))
        end = len(data) - len(data) % self.hop
        result = []
        for i in range(0, end, self.hop):
            block = data[i:i+self.hop]
            self.sample += self.hop
            if not np.isfinite(block).all():
                result.extend(self._off())
                self.lead.feed(block)
                self._clear()
                continue
            result.extend(self._step(block))
        self.pending = data[end:].copy()
        return result

    def _stroke(self):
        blocks = []
        peak = 0
        quiet = 0
        contour = []
        for block, attack, env, _, pitch in self.frames:
            if attack and blocks:
                break
            blocks.append(block)
            if pitch is not None:
                contour.append(pitch)
            peak = max(peak, env)
            quiet = quiet+1 if env < max(self.gate, peak*.06) else 0
            if quiet >= 5:
                blocks = blocks[:-quiet]
                break
        if len(blocks) < 18:
            return None
        # A wide slide can visit enough pitches to look like a chord.
        # Require a nearly continuous, directed trajectory. Occasional
        # pitch estimates from beating chord tones are insufficient.
        if len(contour) >= .70*len(blocks):
            span = abs(contour[-1]-contour[0])
            steps = np.abs(np.diff(contour))
            if span > 1.2 and steps.max() < .85 and steps.sum() < 1.6*span+.4:
                return None
        x = np.concatenate(blocks)
        # Slow rolls can spread over 200 ms. Score the stable overlap, not
        # the attack of the first one or two strings by themselves.
        stop = len(x)
        start = max(min(6*self.hop, stop//6), stop-37*self.hop)
        grip = identify(x[start:stop], self.rate)
        if not grip:
            return None
        strings = grip.strings[::-1] if _upstroke(x, self.rate, grip) else grip.strings
        velocity = int(np.clip(115 + 29*math.log10(max(peak, 1e-8)), 30, 118))
        return strings, velocity, len(x)

    def _step(self, block):
        level = float(np.sqrt(np.mean(block**2)))
        bright = float(np.sqrt(np.mean(np.diff(block, prepend=self.previous)**2)))
        self.previous = block[-1]
        self.envelope.append(level)
        self.brightness.append(bright)
        env = (level + self.envelope[-2])/2 if len(self.envelope)>1 else level
        attack = self.attack is None and level > 1.4*self.gate
        restrike = False
        if len(self.envelope) == 11 and level > self.gate*2:
            past = max(self.gate, sum(list(self.envelope)[:7])/7)
            treble = max(self.gate*.12, sum(list(self.brightness)[:7])/7)
            rise = env > 2.2*past and bright > 1.45*treble
            attack |= rise or (bright > 3*treble and env > 1.08*past)
            # A brief mute followed by a fresh pick can mark the next
            # stroke even at sixteenth-note speed. Require a valley in both
            # broadband energy and high-frequency energy to reject beating.
            low, dull = self.envelope[-2], self.brightness[-2]
            restrike = (min(low, self.envelope[-3]) < .34*past and dull < .26*treble
                        and self.brightness[-3] < .70*treble
                        and level > max(1.45*low, .19*past)
                        and bright > max(2.10*dull, .25*treble))
        age = (self.sample-self.last_attack)/self.rate
        attack = ((attack and (self.attack is None or age > .195)) or
                  (restrike and .10 < age <= .55))
        if attack:
            self.attack = self.last_attack = self.sample-self.hop
        self.silent = self.silent+1 if env < self.gate else 0
        if self.silent >= 6:
            self.attack = None

        lead = []
        for event in self.lead.feed(block):
            start = self.lead.last_attack
            if event.sample-start > self.rate*.075:
                start = event.sample-round(self.rate*.03)
            lead.append(replace(event, attack=start if event.kind == "note_on" else event.sample))
        pitch = self.lead.trajectory[-1] if self.lead.trajectory and not self.lead.unvoiced else None
        self.frames.append((block.copy(), attack, env, lead, pitch))
        if len(self.frames) < self.LOOKAHEAD:
            return []

        out = []
        _, onset, level, mono, _ = self.frames[0]
        if onset:
            stroke = self._stroke()
            if stroke:
                out.extend(self._off())
                self.notes, velocity, frames = stroke
                self.strumming = True
                self.peak = self.quiet = 0
                at = self.sample-self.LOOKAHEAD*self.hop
                out.extend(NoteEvent(self.sample, "note_on", p, velocity, c, at, frames)
                           for c, p in self.notes)
            elif self.strumming:
                self.strumming = False
                out.extend(self._off())
        self.frames.popleft()
        if self.strumming:
            self.peak = max(level, self.peak)
            self.quiet = self.quiet+1 if level < max(self.gate, self.peak*.065) else 0
            if self.quiet >= 6:
                out.extend(self._off())
        else:
            for event in mono:
                if event.kind == "note_on":
                    out.extend(self._off())
                    self.notes = ((0, event.note),)
                    out.append(replace(event, sample=self.sample))
                elif self.notes == ((0, event.note),):
                    out.extend(replace(e, attack=event.attack) for e in self._off())
        return out
