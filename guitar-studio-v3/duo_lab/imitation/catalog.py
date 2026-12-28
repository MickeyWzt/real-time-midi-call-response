from __future__ import annotations
from dataclasses import dataclass
@dataclass(frozen=True,slots=True)
class Note:
    time:float
    string:int
    pitch:int
    hold:float

@dataclass(frozen=True,slots=True)
class Score:
    length:float
    beat:float
    origin:float
    notes:tuple[Note,...]
