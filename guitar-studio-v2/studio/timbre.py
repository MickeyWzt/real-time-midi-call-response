"""Multi-resolution timbre features for identifying the guitar, not its song."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import fft,ndimage
from scipy.special import expit,softmax
from .instrument import ROOT

S=24000
NFFT=2048
GRID=np.geomspace(55.,11250.,45)
BINS=np.maximum.accumulate(np.rint(GRID*NFFT/S).astype(int)-np.arange(len(GRID)))+np.arange(len(GRID))
win=np.hanning(1104).astype('f')
bands=np.array([0,16,22,27,31,35,40])
TARGETS=('steel','nylon','electric')
HEADS=('family','pickup','gain','amp','space')
DIMS=(3,5,4,3,4)

def measure(y):
    """Sustained spectra and the contrast between attack, body and floor."""
    y=np.asarray(y,'f')
    if len(y)<len(win)+720:y=np.pad(y,(0,len(win)+720-len(y)))
    x=np.lib.stride_tricks.sliding_window_view(y,len(win))[::384]*win
    z=abs(fft.rfft(x,NFFT,axis=1))
    power=np.add.reduceat(z*z,BINS,axis=1)[:,:-1]
    energy=power.sum(1)
    use=energy>max(float(energy.max())*.013,1.e-12)
    if np.count_nonzero(use)<2:use[:]=True
    p=power[use];v=z[use,5:965]
    a=(p.sum(1)+1.e-9)[:,None]
    db=10*np.log10(np.maximum(p/a,1.e-8))
    shape=np.diff(db,n=2,axis=1)
    broad=10*np.log10(np.maximum(np.add.reduceat(p,bands,axis=1)/a,1.e-8))
    peaks=v.reshape(len(v),40,24)
    contrast=np.log((peaks.max(2)+1.e-7)/(peaks.mean(2)+1.e-7))
    harmonic=contrast.reshape(len(peaks),10,4).mean(2)
    loud=10*np.log10(a[:,0])
    delta=np.diff(loud,prepend=loud[0]-.1)
    edge=np.clip(delta/4.,0,1)+.09
    slope=np.diff(broad,axis=1)
    attack=np.average(broad,0,weights=edge)-broad.mean(0)
    crest=np.log(max(1.,np.max(abs(y))/max(1.e-7,float(np.sqrt(np.mean(y*y)))) ))
    # Preserve spectral roll-off independent of the exact note being played.
    fl=np.cumsum(p/a,axis=1)
    rolloff=np.stack([np.argmax(fl>t,axis=1) for t in (.8,.95,.99,.998,.9998)],1)
    smooth=ndimage.gaussian_filter1d(broad,1.,axis=0)
    grain=np.abs(broad-smooth).mean(0)
    return np.r_[db.mean(0),db.std(0),db.max(0),abs(shape).mean(0),
            broad.mean(0),broad.std(0),slope.mean(0),slope.std(0),attack,grain,
            harmonic.mean(0),harmonic.std(0),rolloff.mean(0),rolloff.std(0),
            crest,np.std(loud),np.std(delta),np.mean((v.max(1)**2)/a[:,0])].astype('f')

@lru_cache(2)
def load(name='timbre'):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as z:return dict(z)

def predict(x,w):
    y=np.clip((x-w['mean'])/w['std'],-5.,5.)
    for n in ('0','1','2'):
        y=y@w['w'+n]+w['b'+n]
        y*=expit(y)
    return y@w['head']+w['bias']

def classify(parts,model='timbre'):
    z=predict(np.stack([measure(x) for x in parts]),load(model))
    out={}
    for k,logits in zip(HEADS,np.split(z,np.cumsum(DIMS)[:-1],axis=1)):
        soft=softmax(logits/1.24,axis=1)
        out[k]=.66*soft.mean(0)+.34*softmax(logits.mean(0)/1.38)
    return out
