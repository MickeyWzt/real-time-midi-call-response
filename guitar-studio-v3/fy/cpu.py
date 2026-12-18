"""Single-frame NumPy implementation of the two trained GRUs. No pickle or GPU."""
from functools import lru_cache
import numpy as np
from scipy.special import expit, log_softmax
from .paths import MODELS
from .ear import BINS


@lru_cache(2)
def weights(name):
    with np.load(MODELS/(name+'.npz'),allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def linear(w,key,x):
    return x@w[key+'.weight'].T+w[key+'.bias']


def silu(x):
    return x*expit(x)


def gru(w,key,x,h):
    # PyTorch GRU order: reset, update, candidate. Apply reset after the
    # recurrent projection, including the candidate's recurrent bias.
    a = x@w[key+'.weight_ih_l0'].T+w[key+'.bias_ih_l0']
    b = h@w[key+'.weight_hh_l0'].T+w[key+'.bias_hh_l0']
    m = h.shape[-1]
    gates = expit(a[..., :2*m]+b[..., :2*m])
    candidate = np.tanh(a[...,2*m:]+gates[...,:m]*b[...,2*m:])
    return candidate+gates[...,m:]*(h-candidate)


class Policy:
    def __init__(self):
        self.w = weights('partner')
        self.ear = np.zeros((2,80),'f')
        self.joint = np.zeros(112,'f')
        self.pulse = np.zeros(48,'f')
        self.history = np.zeros((2,60),'f')

    def step(self,v):
        w = self.w
        a = linear(w,'inp.0',v)
        centered = a-a.mean(1,keepdims=True)
        a = centered/np.sqrt((centered*centered).mean(1,keepdims=True)+1e-5)
        e = silu(a*w['inp.1.weight']+w['inp.1.bias'])
        self.ear = gru(w,'ear',e,self.ear)
        heard = linear(w,'hearing',np.r_[e[0],self.ear[0]])
        role = linear(w,'role',self.ear[0])[0]
        flux = v[:,BINS:2*BINS]
        fast = flux.reshape(2,12,6).mean(-1)
        both = np.concatenate([self.ear,fast,v[:,-6:]],axis=1).ravel()
        self.joint = gru(w,'joint',both,self.joint)
        decision = linear(w,'decide.3',silu(linear(w,'decide.0',self.joint)))
        detail = flux.reshape(2,6,12).mean(-1)*5
        level = v[:,:BINS].mean(-1,keepdims=True)
        inputs = np.concatenate([detail,level,v[:,-6:]],axis=1)
        fresh = linear(w,'pulse.local.2',silu(linear(w,'pulse.local.0',inputs)))
        self.history[:,:-1] = self.history[:,1:]
        self.history[:,-1] = np.clip(detail.mean(-1)+np.maximum(v[:,-6:-2],0).mean(-1),0,2)
        grid = silu(linear(w,'pulse.grid.0',self.history.ravel()))
        self.pulse = gru(w,'pulse.time',np.r_[fresh.ravel(),grid],self.pulse)
        decision[0] = .75*linear(w,'pulse.logits',self.pulse)[1]+.25*decision[0]
        return expit(decision),float(expit(role)),expit(heard)


def context(short,long,pitch,previous,seconds):
    def rel(profile):
        return np.roll(profile,-pitch)/(profile.max()+.01)
    return np.concatenate([rel(short),rel(long),np.eye(25)[int(np.clip(pitch-previous,-12,12))+12],
                           [(pitch-65)/10, min(1.,seconds)]]).astype('f')


class Motion:
    def __init__(self):
        self.w = weights('phrase')
        self.h = np.zeros(56,'f')

    def predict(self,short,long,line,gap):
        p = line[-1] if line else 65
        x = context(short,long,p,line[-2] if len(line)>1 else p,gap)
        if gap>2:
            self.h.fill(0.)
        self.h = gru(self.w,'step',silu(linear(self.w,'emb.0',x)),self.h)
        out = linear(self.w,'head',self.h)
        return log_softmax(out[:25]),expit(out[25:])
