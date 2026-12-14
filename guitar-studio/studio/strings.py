"""Guitar positions. Internally strings are numbered 0 (low E) to 5 (high E)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import itertools

TUNING = (40, 45, 50, 55, 59, 64)
NAMES = "C C# D Eb E F F# G Ab A Bb B".split()
SCALE = {n: i for i, n in enumerate("C C# D D# E F F# G G# A A# B".split())}
SCALE.update({n: i for i, n in enumerate("C Db D Eb E F Gb G Ab A Bb B".split())})

INTERVALS = {
    "": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10),
    "maj7": (0, 4, 7, 11), "sus2": (0, 2, 7), "sus4": (0, 5, 7),
    "5": (0, 7), "add9": (0, 2, 4, 7), "6": (0, 4, 7, 9),
}
SEEDS = {
    "": ("022100", "x02220", "xx0232", "x32010", "320003", "320033"),
    "m": ("022000", "x02210", "xx0231"),
    "7": ("020100", "x02020", "xx0212", "320001"),
    "m7": ("020000", "x02010", "xx0211", "x02013"),
    "maj7": ("xx0222", "x02120", "x32000", "xx3210"),
    "sus2": ("x02200", "xx0230"), "sus4": ("022200", "x02230", "xx0233"),
    "5": ("022xxx", "x022xx", "xx023x"), "add9": ("x32033", "024100"),
    "6": ("x02222", "xx0202"),
}


@dataclass(frozen=True)
class Shape:
    root: int
    quality: str
    frets: tuple[int, ...]

    @property
    def name(self):
        return NAMES[self.root] + self.quality

    @property
    def strings(self):
        return tuple((i, t+f) for i, (t, f) in enumerate(zip(TUNING, self.frets)) if f >= 0)

    @property
    def notes(self):
        return tuple(n for _, n in self.strings)

    @property
    def pos(self):
        return min((f for f in self.frets if f > 0), default=0)


@lru_cache(1)
def shapes():
    library = {}
    for quality, patterns in SEEDS.items():
        for pattern in patterns:
            for shift in range(1 if pattern in ("x32010", "320003", "320033", "320001",
                                               "x32000", "x32033", "024100") else 13):
                frets = tuple(-1 if x == "x" else int(x) + shift for x in pattern)
                root = next(t+f for t, f in zip(TUNING, frets) if f >= 0) % 12
                grip = Shape(root, quality, frets)
                assert {(p-root) % 12 for p in grip.notes} == set(INTERVALS[quality]), grip
                library[frets] = grip
    for q, root, first, rotation, octave in itertools.product(("", "m"), range(12), range(4), range(3), (0, 12)):
        pitches = INTERVALS[q]
        pitch = TUNING[first] + octave
        frets = [-1] * 6
        for j in range(3):
            pitch += (root + pitches[(rotation+j) % 3] - pitch) % 12
            frets[first+j] = pitch - TUNING[first+j]
        used = frets[first:first+3]
        if min(used) >= 0 and max(used) <= 17 and max(used)-min(used) <= 4:
            library[tuple(frets)] = Shape(root, q, tuple(frets))
    return tuple(sorted(library.values(), key=lambda grip: grip.pos))


def pick_string(note, previous=None):
    """Prefer economical shifts without flattening register jumps to adjacent notes."""
    options = [(i, note-t) for i, t in enumerate(TUNING) if 0 <= note-t <= 24]
    if not options:
        raise ValueError(f"out of range: {note}")
    pos, prev = (0, -1) if previous is None else (previous[1] - TUNING[previous[0]], previous[0])
    return min(options, key=lambda p: (abs(p[1]-pos) * .6 + p[1] * .3 + abs(p[0]-prev) * .32
                                       - .75 * (p[1] == 0)))[0]
