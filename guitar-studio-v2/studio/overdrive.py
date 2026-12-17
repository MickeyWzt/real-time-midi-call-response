"""Select a measured circuit family. Output is conditional on drive evidence."""
from functools import lru_cache
import numpy as np
from scipy.special import softmax
from .instrument import ROOT

@lru_cache(1)
def weights():
    with np.load(ROOT/'models/overdrive.npz',allow_pickle=False) as z:return dict(z)

def encode(x,w):
    normalized=np.clip((x-w['center'])/w['width'],-5.,5.)
    z=normalized@w['project']
    z2=(z*z).sum(-1,keepdims=True)
    distance=np.maximum(0.,z2+w['norms']-2.*(z@w['centers'].T))
    return np.column_stack([np.exp(-distance/w['scale']),z*.04,np.ones((len(x),1))])

def scores(features,w):
    return (encode(features,w)@w['coef']).astype('f')

def identify(features):
    y=scores(features,weights())*6.
    return .49*softmax(y,-1).mean(0)+.51*softmax(y.mean(0))

def setting(clips,level,selection,previous=None):
    if level<.041:return -1,()
    if selection=='crunch':return 0,()
    if selection=='drive':return 2,()
    from .timbre import measure
    points=np.unique(np.linspace(0,len(clips)-1,min(4,len(clips)),dtype=int))
    prob=identify(np.stack([measure(clips[k]) for k in points]))
    arm=int(np.argmax(prob[1:]))
    if max(prob[1:])<.49:arm=0 if level<.60 else 2 if level>.81 else 1
    if previous and previous.pedal>=0 and abs(level-previous.drive)<.19 and (
            len(clips)<3 or max(prob[1:])<.73):arm=previous.pedal
    return arm,tuple(map(float,prob))
