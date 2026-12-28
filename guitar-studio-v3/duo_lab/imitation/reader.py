"""Lightweight, causal evaluation of the expression network, without torch."""
from __future__ import annotations
from collections import deque
from functools import lru_cache
import numpy as np
from scipy.special import expit
from fy.paths import MODELS
from .partials import K,D,H,AT
from .controls import inputs,path

FILE=MODELS/'modes07.npz'

class ModeReader:
    def __init__(self,file=FILE):
        with np.load(file,allow_pickle=False) as data:self.w=dict(data)
        for v in self.w.values():
            if not np.isfinite(v).all():raise ValueError('model contains invalid values')
    def start(self):
        return np.zeros(self.w['slow.weight_hh_l0'].shape[1],'f')
    def one(self,x,state):
        w=self.w
        first=np.clip((x.astype('f')-w['mu'])/w['sd'],-4.,4.)
        h=np.tanh(w['projection.weight']@first+w['projection.bias'])
        i=w['slow.weight_ih_l0']@h+w['slow.bias_ih_l0']
        m=w['slow.weight_hh_l0']@state+w['slow.bias_hh_l0']
        a,b=len(state),len(state)*2
        gates=expit(i[:b]+m[:b])
        cell=np.tanh(i[b:]+gates[:a]*m[b:])
        nxt=cell+gates[a:]*(state-cell)
        v=np.tanh(w['mix.weight']@np.concatenate([h,nxt])+w['mix.bias'])
        out=w['response.weight']@v+w['response.bias']
        return out.reshape(K,D+1)*w['scale']+w['bias'],nxt

    def predict(self,x):
        state=self.start()
        result=[]
        for design in x:
            row,state=self.one(design,state)
            result.append(row)
        return np.stack(result)


@lru_cache(maxsize=1)
def reader():
    return ModeReader()


def controls(raw,move,weight=0.):
    """Map relative partial levels to RMS values at sparse time landmarks."""
    amp=raw[:,0]
    live=float(np.clip(20.*np.log10(move.velocity/.46),-12.,6.))*weight
    amp=amp+live
    shade=raw[:,2:].copy()
    total=10*np.log10(np.maximum(1.e-9,np.sum(10**(.1*shade[:,:H]),axis=1)))
    out=np.empty((K,D))
    out[:,0]=np.clip(raw[:,1],-28.,28.)
    out[:,1:]=shade+amp[:,None]
    out[:,1:1+H]-=total[:,None]
    out[AT>move.hold-.009]=np.nan
    return out


def predict(moves):
    raw=reader().predict(inputs(moves))
    return np.stack([controls(y,m) for y,m in zip(raw,moves,strict=True)])

if __name__=='__main__':
    from .catalog import BASE,write_json
    with np.load(BASE/'inference-check.npz',allow_pickle=False) as f:
        x,y=f['x'],f['y']
    diff=abs(reader().predict(x)-y)
    result=dict(absolute=float(diff.max()),mean=float(diff.mean()),notes=len(x))
    print(result)
    assert result['absolute']<.015
    write_json(BASE/'inference.json',result)
