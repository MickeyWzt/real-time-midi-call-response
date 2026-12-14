"""Autoregressive gesture model. Feature code is shared by fitting and generation."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit, log_softmax

WEIGHTS = Path(__file__).resolve().parents[1] / 'models' / 'phrasing.npz'
GAPS = np.array([.125, .25, 1/3, .5, 2/3, .75, 1., 1.25, 1.5, 2., 2.5, 3., 4.], 'f')
GATES = np.array([.125, .25, .50, .75, 1., 1.5, 2.75], 'f')
LEVELS = np.array([.46, .72, 1., 1.26, 1.65], 'f')
DIMS = (len(GAPS), 25, 6, len(GATES), len(LEVELS), 2)
HEADS = ('gap','interval','strings','duration','accent','direction')
CUTS = np.cumsum(DIMS)[:-1]
WIDTH = sum(DIMS) + 15


def buckets(event, prev, beat):
    gap = -1 if prev is None else int(np.abs(GAPS - (event.t-prev.t)/beat).argmin())
    motion = -1 if prev is None else min(24,max(0,event.notes[-1]-prev.notes[-1]+12))
    gate = int(np.abs(GATES-event.duration/beat).argmin())
    level = int(np.abs(LEVELS-event.gain).argmin())
    return (gap, motion, len(event.notes)-1, gate, level, int(event.up) if event.up is not None else -1)


def encode(event, prev, beat, position, accompaniment):
    arr = np.zeros(WIDTH, 'f')
    base = 0
    for i,k in zip(buckets(event,prev,beat),DIMS):
        if i>=0:
            arr[base+i] = 1.
        base += k
    angle = np.pi*position
    arr[base:] = [
        np.sin(angle*2), np.cos(angle*2), np.sin(angle), np.cos(angle),
        np.sin(angle/2), np.cos(angle/2), float(accompaniment),
        (event.notes[-1]-61)/14., (event.notes[0]-52)/14., (event.notes[-1]-event.notes[0])/24.,
        (event.strings[0][0]-2.5)/3, (event.strings[-1][0]-2.5)/3,
        (beat-.54)*2, float(prev is None), float(event.multi),
    ]
    return arr


class PhraseNet:
    def __init__(self, path=WEIGHTS):
        with np.load(path,allow_pickle=False) as weights:
            for name in ('wi','wh','bi','bh','wo','bo','prior'):
                setattr(self,name,weights[name])
        self.units = self.wh.shape[0]

    def step(self, x, h=None):
        if h is None:
            h = np.zeros((*x.shape[:-1],self.units),'f')
        r,z,n = np.split(x @ self.wi + self.bi, 3, axis=-1)
        u,v,w = np.split(h @ self.wh + self.bh, 3, axis=-1)
        c = np.tanh(n + expit(r+u)*w)
        state = c + expit(z+v)*(h-c)
        logits = state @ self.wo + self.bo
        return state, tuple(log_softmax(k, axis=-1) for k in np.split(logits,CUTS,axis=-1))


@lru_cache(1)
def musician():
    return PhraseNet()
