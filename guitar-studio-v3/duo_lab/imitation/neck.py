"""Tablature can reach frets 19–20, outside the live 06 planner's range."""
from copy import copy
from functools import lru_cache
from duo_lab.tech.body import AcousticStrings,board

@lru_cache(maxsize=1)
def long_neck():
    base=board()
    wide=copy(base)
    wide.map=base.map.copy()
    wide.fallback=base.fallback.copy()
    wide.colours=base.colours.copy()
    for s,p in base.map:
        if (s,p) in base.colours:continue
        source=min((k for k in base.colours if k[0]==s),key=lambda k:abs(k[1]-p))
        wide.map[s,p]=base.map[source]
        wide.fallback[s,p]=source
        wide.colours[s,p]=base.colours[source]
    return wide


class ScoreStrings(AcousticStrings):
    def __init__(self,seed=7):
        super().__init__(seed)
        # The take's centre pitch is preserved. voice() resamples to the
        # requested fret, including when a position is played repeatedly.
        self.bank=long_neck()
