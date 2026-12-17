"""A conditional distribution over coherent whole right-hand movements.

A hidden state is shared by all contacts in one recurrence. Marginalizing
it makes pressure, damping and the decision whether to strike dependent
at long distances. No training sequence is retained by the model.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit,log_softmax,softmax

MODEL='passage_1'
STATES=9
DIM=6
def structure(x,w):
    z=((x-w['mean'])/w['scale']).clip(-4.,4.)
    h=z@w['Wi']+w['Bi']
    for k,d in enumerate((1,2,4)):
        y=h*expit(h)
        mix=np.concatenate([np.roll(y,d,axis=-2),y,np.roll(y,-d,axis=-2)],-1)
        h=h+mix@w['W'+str(k)]+w['B'+str(k)]
    y=h*expit(h)
    state=np.mean(y,axis=-2)@w['Ws']+w['Bs']
    a=y@w['Wo']+w['Bo']
    b=a.reshape(*x.shape[:-1],STATES,DIM,4)
    return state,b[...,0],b[...,1:]

@lru_cache(3)
def params(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz')) as fd:return dict(fd)
def model(x,w=None):
    state,z,motion=structure(x,params() if w is None else w)
    return log_softmax(state),log_softmax(z,axis=-1),motion
