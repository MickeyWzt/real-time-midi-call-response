"""Estimate sounding harmony across interrupted attacks and moving bass.

All tonic candidates share one classifier. Circular pitch-class coordinates
keep transposition covariance in the classifier and let the acoustics
distinguish a recurring grip from the incomplete upper strings it exposes.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.special import expit,log_softmax

NAME='grip_1'
QUAL=('','m','7','m7','maj7','5','6','sus4','dim','other')
K=len(QUAL)
STEP=10

def available():
    return (Path(__file__).resolve().parents[1]/'models'/(NAME+'.npz')).is_file()

@lru_cache(1)
def kernels():
    pitch=np.arange(32,112)
    pc=np.eye(12,dtype='f')[pitch%12]
    xs=[pc*((pitch>=a)&(pitch<=b))[:,None] for a,b in ((37,53),(40,60),(49,71),(55,79),(62,86),(73,97))]
    return np.stack(xs,axis=2).reshape(80,-1)

def describe(raw):
    """Relative spectrogram peaks in several string registers and time spans."""
    a=raw[:,1,:]
    level=np.maximum(.000001,np.max(a,1,keepdims=True))
    # A string need not be the strongest note. Retain the attack of the
    # thumb in a neighbouring register even under a stronger upper chord.
    sharp=np.maximum(.0,a-.38*(np.roll(a,1,1)+np.roll(a,-1,1)))
    sharp=np.power(sharp/level,.67)
    activity=(level/np.maximum(.00003,ndimage.maximum_filter1d(level,137,axis=0))).clip(.0,1.)**.47
    proj=(sharp@kernels()).reshape(-1,12,6)*activity[:,:,None]
    curve=[]
    for width in (21,77,181):
        f=ndimage.uniform_filter1d(proj.astype('d'),width,axis=0,mode='nearest')[::STEP].astype('f')
        f=f/np.maximum(.033,f.max(1,keepdims=True))
        curve.append(f)
    return np.concatenate(curve,axis=2).transpose(0,2,1).copy()

@lru_cache(1)
def model():
    with np.load(Path(__file__).resolve().parents[1]/'models'/(NAME+'.npz'),allow_pickle=False) as f:
        return dict(f)

def aligned(x):
    p=(np.arange(12)[:,None]+np.arange(12))%12
    return x[:,:,p].transpose(0,2,1,3).reshape(len(x)*12,-1)

def scores(x,w=None):
    if w is None:w=model()
    h=aligned(x)
    for i in range(3):
        h=h@w['w'+str(i)]+w['b'+str(i)]
        if i<2:h*=expit(h)
    return h.reshape(len(x),12*K)

def sequence(logits):
    """Variable-length chords via a change penalty on the whole excerpt.

    No song-specific chord sequence. An ambiguous middle register is
    resolved with both sides of the current gesture.
    """
    likelihood=log_softmax(logits/1.49,axis=1)
    y=np.maximum(-5.,likelihood-likelihood.max(1,keepdims=True))
    states=np.arange(y.shape[1])
    root=states//K
    switch=4.85+1.75*(root[None,:]!=root[:,None])
    switch[states,states]=0.
    cost=y[0]
    path=[]
    for row in y[1:]:
        pairs=cost[:,None]-switch
        best=pairs.argmax(0)
        path.append(best)
        cost=row+pairs[best,states]
    labels=[int(cost.argmax())]
    for link in path[::-1]:labels.append(int(link[labels[-1]]))
    return np.array(labels[::-1])

def evidence(raw,offset):
    if len(raw)<24:return []
    x=describe(raw)
    z=scores(x)
    chain=sequence(z)
    cut=np.r_[0,np.where(np.diff(chain)!=0)[0]+1,len(chain)]
    out=[]
    for a,b in zip(cut,cut[1:]):
        root,q=divmod(int(chain[a]),K)
        p=np.exp(log_softmax(z[a:b]/1.65,axis=1)).reshape(b-a,12,K).mean(0)
        r=float(p[root].sum())
        out.append(dict(start=round(float(offset+a*.1),4),end=round(float(offset+b*.1),4),
                    root=root,quality=QUAL[q],root_conf=round(r,4),confidence=round(float(p[root,q]),4)))
    return out
