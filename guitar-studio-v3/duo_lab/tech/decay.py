"""A relative envelope for a single sounded string, in dB.

Only fingering, duration and recent contact history enter the predictor.
Time after a release is not the time to the next human or machine note.
"""
from __future__ import annotations
from functools import lru_cache
from math import log
import numpy as np
from fy.instrument import OPEN
from fy.paths import MODELS

FILE = MODELS/'decay06.npz'


def features(s,p,h,attached,gap):
    f = p-OPEN[s]
    r = (p-64)/12.
    h = min(h,1.45)
    return np.asarray([s,s<=2,s==5,f==0,f,f>7,r,r*r,min(1.,h),log(h+.03),
                       attached,min(.8,gap),gap<.2,h<.25,h>.5,s*h,h*h,h<.16],float)


class Decay:
    def __init__(self):
        with np.load(FILE,allow_pickle=False) as a:
            self.mu=a['mu']
            self.sd=a['sd']
            self.w=a['w']
            self.b=a['b']

    def predict(self,s,p,h,attached,gap):
        x=features(s,p,h,attached,gap)
        return self.b+np.sum(np.clip((x-self.mu)/self.sd,-3.,3.)*self.w,axis=1)


@lru_cache(maxsize=1)
def decay():
    return Decay()
