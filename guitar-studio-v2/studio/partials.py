"""Learn how partials change *between* frets, independent of the phrase.
The estimator receives normalized relative magnitudes at three ages per
string. The real winding, attack noise, tuning and phase stay in the source.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy import fft,ndimage,signal
from scipy.special import expit,softmax
from .instrument import ROOT
from .strings import TUNING

P=24
TIMES=((.003,.060),(.039,.157),(.158,.333))
MEAN=-27.
STD=16.
OCT=np.log(2.)/12.
AGES=len(TIMES)
def freq(p):return 440.*2.**((p-69)/12.)

@lru_cache(800)
def coordinates(p,sr,bins):
    f=freq(p)*bins/sr
    hz=f*np.arange(1,P+1)
    band=np.minimum(.335*f,np.maximum(1.35,hz*.022+.037*f))
    idx=np.round(hz[:,None]+band[:,None]*np.linspace(-1.,1.,23)).astype('i')
    return np.clip(idx,1,bins//2-1),hz<bins*.452

@lru_cache(64)
def window(n):
    win=np.hanning(n).astype('f')
    win.flags.writeable=False
    return win

def view(y,p,sr):
    """Robust peak estimates centered on theoretical inharmonic partials."""
    bins=4096 if sr<=24000 else 8192
    index,valid=coordinates(p,sr,bins)
    result=[];known=[]
    for a,b in TIMES:
        x=y[round(a*sr):round(b*sr)]
        if len(x)<.032*sr or (a>.11 and len(x)<.041*sr):
            known.append(False);result.append(np.zeros(P,'f'));continue
        win=window(len(x))
        spec=abs(fft.rfft(x*win,bins))
        level=spec[index].max(1)*valid
        norm=float(np.linalg.norm(level))
        if norm<.0001 or norm<.27*np.linalg.norm(spec)*math.sqrt(len(x)/bins):
            known.append(False);result.append(np.zeros(P,'f'));continue
        relative=20.*np.log10(np.maximum(level/norm,.00135))
        relative[~valid]=-56.
        result.append(relative);known.append(True)
    if not known[1]:return None
    for i,k in enumerate(known):
        if not k:result[i]=result[1].copy()
    return np.stack(result).astype('f'),known

@dataclass(frozen=True)
class Identity:
    pitch:tuple=()
    strings:tuple=()
    magnitudes:tuple=()
    velocity:tuple=()
    known:tuple=()
    def __len__(self):return len(self.pitch)

def read(y,sr,events):
    pitch=[];strings=[];mags=[];velocity=[];known=[]
    for g in events[-36:]:
        if len(g.strings)!=1 or g.duration<.082 or g.articulation in (
                'bend-like','harmonic','slide-like','trill','tremolo','palm-mute'):continue
        s,p=g.strings[0]
        clip=y[round(g.t*sr):round((g.t+min(.34,g.duration))*sr)]
        out=view(clip,p,sr)
        if out is None:continue
        amp,ids=out
        pitch.append(p);strings.append(s);velocity.append(g.gain)
        mags.append(amp);known.append(tuple(ids))
    # Compact robust per-string observations. Do not store the playing order.
    keep=sorted(set(zip(strings,pitch)))
    if not keep:return Identity()
    values=[];gain=[];available=[]
    for s,p in keep:
        take=[j for j in range(len(pitch)) if pitch[j]==p and strings[j]==s]
        v=np.median([mags[j] for j in take],0)
        values.append(tuple(tuple(map(float,row)) for row in np.round(v,3)))
        gain.append(float(np.median([velocity[j] for j in take])))
        available.append(tuple(map(float,np.mean([known[j] for j in take],0))))
    return Identity(tuple(p for s,p in keep),tuple(s for s,p in keep),tuple(values),
                    tuple(gain),tuple(available))

@lru_cache(2)
def weights(name='partial_1'):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as z:return dict(z)

def activate(x):return x*expit(x)

def run(probes,meta,target,w):
    """Batch x context x 3 x P, context metadata and query metadata.
    Query contains no information from the requested pitch's audio.
    """
    n,h=probes.shape[:2]
    y=(probes.reshape(n,h,-1)-MEAN)/STD
    q=target[:,None,:]
    both=np.concatenate([meta,np.broadcast_to(q,meta.shape[:2]+(target.shape[1],)),
                         meta[:,:,:3]-q[:,:,:3],np.abs(meta[:,:,:3]-q[:,:,:3])],axis=2)
    u=np.concatenate([y,both],axis=2)
    z=activate(u@w['enc']+w['first'])
    z+=activate(z@w['hidden']+w['second'])
    score=z@w['score']+w['prior']
    alpha=softmax(score,axis=1)
    layers=np.concatenate([np.concatenate([z,y],2).transpose(0,2,1)@alpha],2)
    pooled=layers.transpose(0,2,1).reshape(n,-1)
    d=np.column_stack([target,pooled])
    r=activate(d@w['a']+w['ab'])
    r+=activate(r@w['b']+w['bb'])
    adjust=r@w['result']+w['rb']
    prior=y.transpose(0,2,1)@alpha[:,:,:1]
    return ((adjust+prior[:,:,0])*STD+MEAN).reshape(n,AGES,P)

def query(p,s,g,family):
    return np.asarray([(p-58.)/17.,(s-2.5)/2.5,(p-TUNING[s]-8.)/9.,
               np.clip((g-1.)*1.75,-1.4,1.4),float(family=='steel'),float(family=='electric')],'f')

def project(identity,targets,family,name='partial_1'):
    if not len(identity) or not targets:return {}
    q=np.stack([query(p,s,g,family) for s,p,g in targets])
    meta=np.stack([np.r_[query(p,s,g,family),available] for p,s,g,available in
            zip(identity.pitch,identity.strings,identity.velocity,identity.known)]).astype('f')
    curve=np.asarray(identity.magnitudes,'f')
    def expand(a):return np.broadcast_to(a,(len(targets),*a.shape))
    result=run(expand(curve),expand(meta),q,weights(name))
    pred={}
    for (s,p,g),estimate in zip(targets,result):
        gap=abs(np.asarray(identity.pitch)-p)+2.1*abs(np.asarray(identity.strings)-s)
        consistent=np.exp(-.72*gap)
        closest=consistent.max()
        mix=.79*closest**.67
        if mix>.018:
            exact=np.average(curve,axis=0,weights=consistent**2)
            estimate=estimate*(1.-mix)+exact*mix
        strength=.52+.3*closest**.34+.16*min(1.,len(identity)/5.)
        pred[s,p]=(np.clip(estimate,-56.,0.),strength)
    return pred
