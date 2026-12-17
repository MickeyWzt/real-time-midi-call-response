"""Full-phrase guitar transcription. This pass has future context and is never
used for the low-latency display of a new attack."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit
from .features import spectrum,features

class ContextEar:
    def __init__(self,file):
        with np.load(file,allow_pickle=False) as z:
            self.layers=[(int(d),z[f'w{i}'].copy(),z[f'b{i}'].copy()) for i,d in enumerate(z['dilations'])]
    def logits(self,x):
        z=np.concatenate([x,x-np.pad(x[:-2],((2,0),(0,0)),mode='edge') if len(x)>2 else np.zeros_like(x)],axis=1)
        for k,(d,w,b) in enumerate(self.layers):
            if d:
                padded=np.pad(z,[(d,d),(0,0)])
                u=np.concatenate([padded[i*d:i*d+len(z)] for i in range(3)],axis=-1)
            else:u=z
            new=u@w+b
            if k+1<len(self.layers):
                new*=expit(new)
                z=new if k==0 else z+new*.65
            else:z=new
        return z
    def predict(self,pcm,sr):
        return expit(self.logits(features(spectrum(pcm,sr))))

@lru_cache(3)
def context_ear(name='ensemble'):
    return ContextEar(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'))
