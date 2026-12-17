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
        self.raw=None
        self.long=None
        self.paired=None
        self.fast=None
        self.audio=None
        self.tones={}
        self.curves={}
        self.prefix_frames=0
        self.tone_hits=0
        self.curve_hits=0

    def shared(self,x):
        old=self.previous
        if old is None or old.audio is None:return 0
        n=min(len(x),len(old.audio))//HOP-8
        if n<=0 or not np.array_equal(x[:n*HOP+768],old.audio[:n*HOP+768]):return 0
        return n

    def raw_grid(self,x):
        # The detector and the hand share the same two filter banks.
        self.audio=x
        n=self.shared(x)
        old=self.previous
        if n>0 and old.raw is not None:
            start=max(0,n-8)
            self.raw=np.concatenate([old.raw[:n],spectrum(x[start*HOP:],SR)[n-start:]])
        else:self.raw=spectrum(x,SR)
        return self.raw

    def forecast(self,x,feat,model,slot,back,future):
        from scipy.special import expit
        old=self.previous
        keep=self.shared(x)-future-2
        known=getattr(old,slot,None)
        if known is not None and keep>back+6:
            start=max(0,keep-back-4)
            z=expit(model.logits(feat[start:]))
            result=np.concatenate([known[:keep],z[keep-start:]])
        else:result=expit(model.logits(feat))
        setattr(self,slot,result)
        return result

    def chord_views(self,x,feat):
        from .context_ear import context_ear
        net=context_ear();d=sum(a for a,_,_ in net.layers)
        base=self.forecast(x,feat,net,'long',d+2,d)
        # Gate double inference on the acoustic evidence only. Single voices
        # and note transitions retain the more general detector.
        core=base[base[:,0]>.27]
        if len(core)<5 or np.mean((core[:,28]>.50)&(core[:,1]>.78))<.48:return base
        net=context_ear('paired_1');d=sum(a for a,_,_ in net.layers)
        return base*.60+self.forecast(x,feat,net,'paired',d+2,d)*.40

    def grid(self,x,build):
        old=self.previous
        self.audio=x
        n=self.shared(x)
        if self.raw is None:self.raw_grid(x)
        if n>0 and old.features is not None:
            start=max(0,n-8)
            raw=np.log(np.maximum(self.raw,1.e-8))
            extra=partial_grid(x[start*HOP:])[n-start:]
            peak=np.concatenate([old.features[:n,2],np.log(np.maximum(extra,1.e-8))])
            self.features=np.concatenate([raw,peak[:,None,:]],axis=1)
            self.prefix_frames=n
        else:self.features=build(x,self.raw)
        return self.features

    def prepare(self,audio,sr):
        # No pitch or note decisions are frozen. Keep margins for the finite
        # support on BOTH sides of every future-dependent detector.
        from .features import mono,change_rate,features
        from .detect import ear
        from .hand import representation
        x=change_rate(mono(audio),sr,SR)
        feat=features(self.raw_grid(x))
        self.chord_views(x,feat)
        self.forecast(x,feat,ear(),'fast',ear().back,ear().future)
        self.grid(x,representation)
        return self.release()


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
