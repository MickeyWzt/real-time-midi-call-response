"""Standard tuning, strings 6 to 1. Shapes are actual frets, x = muted."""
from dataclasses import dataclass
from functools import lru_cache

TUNING = (40, 45, 50, 55, 59, 64)
NAMES = "C C# D D# E F F# G G# A A# B".split()
# Movable grips. Include inversions on all four groups of three adjacent strings.
GRIPS = {
    "": ("022100", "x02220", "xx0232", "x32010", "320003", "320033"),
    "m": ("022000", "x02210", "xx0231"),
    "7": ("020100", "x02020", "xx0212", "320001"),
    "m7": ("020000", "x02010", "xx0211"),
    "maj7": ("xx0222", "x02120", "x32000", "xx3210"),
    "sus2": ("x02200", "xx0230"),
    "sus4": ("022200", "x02230", "xx0233"),
    "5": ("022xxx", "x022xx", "xx023x"),
}
INTERVALS = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10),
             "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11),
             "sus2": (0, 2, 7), "sus4": (0, 5, 7), "5": (0, 7)}


@dataclass(frozen=True)
class Shape:
    root: int
    quality: str
    frets: tuple

    @property
    def name(self):
        return NAMES[self.root] + self.quality

    @property
    def strings(self):
        return tuple((6-i, pitch + f) for i, (pitch, f) in enumerate(zip(TUNING, self.frets)) if f >= 0)

    @property
    def pitches(self):
        return tuple(p for _, p in self.strings)

    @property
    def position(self):
        return min((f for f in self.frets if f > 0), default=0)


@lru_cache(maxsize=1)
def shapes():
    result = {}
    for quality, grips in GRIPS.items():
        for grip in grips:
            # Open C and G shapes are not automatically playable with a barre.
            movable = grip not in ("x32010", "320003", "320033", "320001", "x32000")
            for shift in range(13 if movable else 1):
                frets = tuple(-1 if f == "x" else int(f) + shift for f in grip)
                root = next(t+f for t, f in zip(TUNING, frets) if f >= 0) % 12
                shape = Shape(root, quality, frets)
                assert {(p-root) % 12 for p in shape.pitches} == set(INTERVALS[quality]), grip
                result[frets] = shape
    for quality in ("", "m"):
        for root in range(12):
            for first in range(4):
                for inversion in range(3):
                    degrees = INTERVALS[quality]
                    for base in (0, 12):
                        bottom = TUNING[first]
                        p = bottom + (root + degrees[inversion] - bottom) % 12 + base
                        frets = [-1] * 6
                        for j in range(3):
                            p += (root + degrees[(inversion+j) % 3] - p) % 12
                            frets[first+j] = p - TUNING[first+j]
                        span = frets[first:first+3]
                        if min(span) >= 0 and max(span) <= 17 and max(span)-min(span) <= 4:
                            result[tuple(frets)] = Shape(root, quality, tuple(frets))
    return tuple(result.values())
