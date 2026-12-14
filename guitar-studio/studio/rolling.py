"""Retain only repeatable work from the current live phrase.

The same decoder scans the entire take on commit. Gesture boundaries, previous
string position, attack probabilities AND the samples must match before any
earlier pitch measurement can be used. Only the feature grid has a fixed
reuse boundary, excluding the trailing FFT support plus resampling margin.
"""
from __future__ import annotations

import numpy as np
from .features import HOP,SR,spectrum
from .hand import partial_grid


class PhraseCache:
    def __init__(self,previous=None):
        self.previous=previous
        self.features=None
        self.audio=None
        self.tones={}
        self.curves={}
        self.prefix_frames=0
        self.tone_hits=0
        self.curve_hits=0

    def grid(self,x,build):
        old=self.previous
        self.audio=x
        if old is not None and old.features is not None:
            # Analysis is performed at 12 kHz. Every row depends on at most
            # 768 samples to either side. Retain eight 10 ms hops of margin.
            n=min(len(x),len(old.audio))//HOP-8
            if n>0 and np.array_equal(x[:n*HOP+768],old.audio[:n*HOP+768]):
                start=max(0,n-8)
                # A filter-bank matrix multiply can round differently with a
                # different number of rows. Rebuild the two fast bands for the
                # complete batch. Only reuse the expensive per-frame peak map.
                raw=np.log(np.maximum(spectrum(x,SR),1.e-8))
                extra=partial_grid(x[start*HOP:])[n-start:]
                peak=np.concatenate([old.features[:n,2],np.log(np.maximum(extra,1.e-8))])
                self.features=np.concatenate([raw,peak[:,None,:]],axis=1)
                self.prefix_frames=n
        if self.features is None:
            self.features=build(x)
        return self.features

    def voicing(self,x,a,end,prior,measure):
        old=self.previous
        key=(a.frame,a.offset,end,prior,a.prob.tobytes())
        if old is not None and key in old.tones and np.array_equal(x[a.offset:end],old.audio[a.offset:end]):
            item=old.tones[key]
            self.tone_hits+=1
        else:
            item=measure(x,a,end,prior)
        self.tones[key]=item
        return item

    def contours(self,segment,offset,strings,measure):
        old=self.previous
        key=(offset,len(segment),strings)
        if old is not None and key in old.curves and np.array_equal(segment,old.audio[offset:offset+len(segment)]):
            item=old.curves[key]
            self.curve_hits+=1
        else:
            item=measure(segment,strings)
        self.curves[key]=item
        return item

    def release(self):
        # Avoid an ever-growing chain of snapshots or any cross-turn reuse.
        self.previous=None
        return self
