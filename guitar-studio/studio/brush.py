"""Late sweep analysis. Model the chord, pluck direction and stroke width separately."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
import numpy as np
from scipy.special import expit
from .hand import ArrayModel, clips, input_features

PATH=Path(__file__).resolve().parents[1]/'models/brush.npz'
OFFSETS=np.array([-9,-6,-4,-3,-2,-1,*range(12),13,15,17,19,21])
# Collect the same class across six octaves starting at C2 (bank starts at G#1).
FOLD=4+np.arange(12)[:,None]+12*np.arange(6)
INTERVALS=(np.arange(12)[:,None]+np.arange(12))%12


class Brush(NamedTuple):
    pitch: np.ndarray
    broad: float
    up: float
    milliseconds: float


class BrushNet(ArrayModel):
    def __init__(self,path=PATH):
        super().__init__(path)

    def predict(self,y):
        local=self._conv(self._conv(input_features(y),'conv',5),'refine',3)
        folded=local[:,FOLD].reshape(len(y),12,-1)
        by_class=self._fc(folded,'chroma')
        # Circular weight tying. All keys share evidence for thirds, fourths, fifths, etc.
        neighbors=self._fc(by_class[:,INTERVALS].reshape(len(y),12,-1),'relation')
        pitches=self._fc(np.concatenate([by_class,neighbors],-1),'pc',False)[:,:,0]
        activity=self._fc(local,'activity').reshape(len(y),-1)
        global_features=np.concatenate([activity,by_class.mean(1),by_class.max(1)],-1)
        labels=self._fc(self._fc(global_features,'motion'),'out',False)
        return np.concatenate([pitches,labels],-1)

    def infer(self,features,frames):
        if not len(frames):
            return []
        x=clips(features,frames,OFFSETS)
        pred=np.concatenate([self.predict(x[i:i+64]) for i in range(0,len(x),64)],axis=0)
        return [Brush(v[:12],float(v[12]),float(v[13]),float(v[14]*100)) for v in expit(pred)]


@lru_cache(1)
def brush():
    return BrushNet()
