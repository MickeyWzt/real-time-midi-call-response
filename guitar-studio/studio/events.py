"""One event per hand gesture. Within a stroke, each string can move independently."""
from __future__ import annotations

from dataclasses import dataclass, field
from .strings import TUNING, NAMES


@dataclass(frozen=True)
class Touch:
    t: float
    duration: float
    strings: tuple[tuple[int,int], ...]  # low string to high, regardless of stroke
    gain: float = 1.0
    up: bool | None = None
    spread: float = 0.0
    root: int = -1
    quality: str = ""
    articulation: str = "pick"
    pitch_paths: tuple = ()  # (string, ((time since onset, semitones from base), ...))
    confidence: float = 1.
    direction_confidence: float = 0.
    source: int = -1
    ready: float = 0.
    capture: float | None = None
    linked: bool = False  # contiguous with the preceding stroke in the same recording
    dynamics: tuple = ()  # per-string relative gains, same order as strings

    @property
    def multi(self):
        return len(self.strings) > 1

    @property
    def notes(self):
        return tuple(n for _,n in self.strings)

    @property
    def label(self):
        if self.root >= 0:
            return NAMES[self.root]+self.quality
        return "+".join(NAMES[n%12]+str(n//12-1) for n in self.notes)

    def public(self, include_path=True):
        result = dict(start=round(float(self.t),4), duration=round(float(self.duration),4),
                      gain=round(float(self.gain),3), name=self.label,
                      action=self.articulation, direction=None if self.up is None else ("up" if self.up else "down"),
                      spread_ms=round(1000*float(self.spread),1),
                      confidence=round(float(self.confidence),3),
                      direction_confidence=round(float(self.direction_confidence),3) if self.up is not None else None,
                      source=int(self.source), linked=bool(self.linked), earliest_peak_decision_s=round(float(self.ready),4) if self.ready else None)
        paths = dict(self.pitch_paths)
        expressive=self.articulation in ("moving-pair","moving-chord","bend-like","slide-like","vibrato-like")
        def displayed(curve):
            if include_path or len(curve)<=60:
                return curve
            return tuple(curve[round(i*(len(curve)-1)/59)] for i in range(60))
        result["strings"] = [
            dict(string=6-int(s), pitch=int(n), fret=int(n-TUNING[s]),
                 offset_ms=round(1000*self.spread*abs(i-(len(self.strings)-1 if self.up else 0))/max(1,len(self.strings)-1),1),
                 **({"path":[[round(float(t),4), round(float(d),3)] for t,d in displayed(paths[s])]}
                    if s in paths and (include_path or expressive) else {}))
            for i,(s,n) in enumerate(self.strings)]
        return result
