"""Short-term role probe. Inputs are the current and preceding guitar frames only."""
import numpy as np
from scipy.special import expit
from scipy.signal import lfilter
from fy.cpu import linear,silu,weights
from fy.paths import MODELS
from functools import lru_cache

HOME=MODELS
SMOOTH=(.46,.8)

def embedding(x):
    w=weights('partner')
    a=linear(w,'inp.0',x)
    a=a-a.mean(axis=-1,keepdims=True)
    a/=np.sqrt((a*a).mean(axis=-1,keepdims=True)+1e-5)
    return silu(a*w['inp.1.weight']+w['inp.1.bias'])

def batch(x):
    e=embedding(x)
    hist=[lfilter([1-r],[1,-r],e,axis=0).astype('f') for r in SMOOTH]
    return np.concatenate([e,*hist],axis=-1)

@lru_cache(maxsize=2)
def params(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)

class Cue:
    def __init__(self,path=HOME/'cue.npz'):
        self.w=params(path)
        self.history=[np.zeros(112,'f') for _ in SMOOTH]
        self.value=.5

    def push(self,row):
        e=embedding(row)
        for r,h in zip(SMOOTH,self.history):
            h*=r
            h+=(1-r)*e
        w=self.w
        v=np.concatenate([e,*self.history])
        a=silu(w['a']@v+w['b'])
        self.value=float(expit(w['c']@a+w['d']))
        return self.value
