"""Optional real-time timbre. Nothing here imports the reference optimizer.

The planner, its private motor copy, and the last-block veto stay unchanged.
Only ordinary plucked melodic playing receives the learned response. Keep
the dedicated 06 recordings for separate gestures and out-of-domain sweeps.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from fy.instrument import OPEN
from duo_lab.tech.player import TechniqueDuet
from duo_lab.tech.touch import Finger,NOISE,LINK
from .controls import Response,path,voice_shape
from .neck import ScoreStrings

MELODY=('pick','vibrato','staccato','bend')+LINK

class StageStrings(ScoreStrings):
    def __init__(self,seed=7):
        super().__init__(seed)
        self.response=Response()
        self.recent=deque(maxlen=7)
        self.control=None
        self.coloured=0
        self.kept=0

    def add(self,m):
        self.control=None
        if isinstance(m,Finger) and m.kind not in NOISE:
            # Repeated contacts are varied by 06 *after* planning. The model
            # saw the original hands, prior to this variation, during training.
            if self.recent and self.recent[-1].time>m.time:self.recent.clear()
            if m.kind in MELODY:
                fast=self.recent and m.time-self.recent[-1].time<.049
                # A quiet accompaniment or a second note of a chord should
                # retain the intended balance. Never boost it to solo level.
                if not fast and m.velocity>=.225:
                    control=self.response.predict(path(m,self.recent))
                    if m.velocity<.35:control[1]=min(control[1],0.)
                    self.control=control
            self.recent.append(m)
        super().add(m)
        self.control=None

    def render(self,m,rr=0,prev=None):
        raw=super().render(m,rr,prev)
        if self.control is None:
            self.kept+=1
            return raw
        self.coloured+=1
        return voice_shape(raw,m,self.control)


class StageDuet(TechniqueDuet):
    def __init__(self,instrument='nylon',seed=7,brush=False,style=None,expression=True,
                 relay=False,feel='natural',room=True,acoustic=True):
        super().__init__(instrument,seed,brush,style,expression,relay,feel,room,acoustic)
        if instrument!='nylon' or feel=='simple' or not acoustic:return
        if self.output.voices or self.pending.any():raise RuntimeError('unexpected notes at load')
        new=StageStrings(seed)
        new.cursor=self.output.cursor
        self.output=self.decoder.output=new
