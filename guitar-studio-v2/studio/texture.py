"""Number of active strings and note evidence from partially overlapping harmonics."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from .pitch import F0, peaks

PATH = Path(__file__).resolve().parents[1] / 'models' / 'strings.npz'


def inputs(x):
    hz, level = peaks(x)
    if len(hz)==0:
        return np.zeros(len(F0)*6+4,'f')
    partial = np.rint(hz/F0[:,None])
    offset = np.abs(hz-partial*F0[:,None]) / np.maximum(3.3,hz*.015)
    matching = np.exp(-.5*offset**2)*level
    support = [(matching*(partial==i)).max(1) for i in (1,2,3,4,5)]
    energy = (((offset<1.56)&(partial>0))*(level**2)).sum(1) / (level@level)
    return np.r_[np.asarray(support).ravel(),energy,energy.max(),energy.mean(), np.sqrt(level@level)*.25,
                 np.log(max(1,len(hz)))*.23].astype('f')


class StringCounter:
    def __init__(self, path=PATH):
        with np.load(path,allow_pickle=False) as z:
            self.layers = [(z[f'w{i}'],z[f'b{i}']) for i in range(3)]

    def observe(self,x):
        a = inputs(x)
        for i,(w,b) in enumerate(self.layers):
            a = a @ w+b
            if i<2:
                a *= expit(a)
        return softmax(a[:4]),expit(a[4:])


@lru_cache(1)
def counter():
    return StringCounter()
