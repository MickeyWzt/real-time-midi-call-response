"""Analysis by synthesis using spectral responses of the installed instruments.

Compare only matching input pitches. Tone decisions therefore do not depend
on what the composition model will choose to play afterwards.
"""
from __future__ import annotations
from functools import lru_cache
from dataclasses import dataclass
from scipy import ndimage
import numpy as np
from .strings import TUNING
from .instrument import ROOT,FAMILIES

AMPS=('direct','combo','bright')

@lru_cache(1)
def data():
    with np.load(ROOT/'models/palette.npz',allow_pickle=False) as z:
        return z['voices'],z['power']

@dataclass(frozen=True)
class Match:
    errors:np.ndarray
    residual:np.ndarray
    count:int
    def distance(self):
        v,_=data()
        return np.asarray([np.min(self.errors[v[:,0]==i]) for i in range(3)])
    def choose(self,family,pickup,brightness,prior=None):
        v,_=data()
        price=self.errors.copy()
        inst=FAMILIES.index(family)
        price[v[:,0]!=inst]=1.e4
        if family=='electric':
            price+=np.abs(v[:,1]-pickup)*.16+(v[:,2]>0)*.14
            if prior and prior.family==family:
                price+=.39*(v[:,1]!=prior.pickup)+.29*(v[:,2]!=prior.amp)
        else:
            price+=np.abs(v[:,1]-2*brightness)*.48
        best=int(price.argmin())
        correction=self.residual[best]
        return int(v[best,1]),int(v[best,2]),tuple(map(float,correction))

def relative(power):
    norm=power/(np.sum(power,axis=-1,keepdims=True)+1.e-10)
    blurred=ndimage.gaussian_filter1d(norm,.57,axis=-1,mode='nearest')
    return 10*np.log10(np.maximum(blurred,2.e-7))

def match(y,events,spectra,sr):
    voices,power=data()
    signal_rows=[];hypotheses=[];gains=[]
    pool=[g for g in events[-48:] if g.duration>=.09 and g.confidence>.22 and g.strings]
    if len(pool)>16:
        pool=[pool[i] for i in np.linspace(0,len(pool)-1,16,dtype=int)]
    for g in pool:
        start=round((g.t+min(.04,g.duration*.19))*sr)
        z=y[start:round((g.t+min(.222,g.duration*.93))*sr)]
        if len(z)<.058*sr:continue
        signal_rows.append(spectra(z)[0].mean(0))
        notes=tuple((s,min(22,max(0,p-TUNING[s]))) for s,p in g.strings)
        hypotheses.append(sum(power[:,s,f] for s,f in notes))
        gains.append(np.clip(g.gain,.54,1.62)*min(1.,g.duration/.15))
    if not hypotheses:return None
    desired=relative(np.stack(signal_rows))
    actual=relative(np.stack(hypotheses))
    diff=desired[:,None,:]-actual
    # The absolute note level and a modest change in recording gain are
    # nuisances. Ignore weak sub-bass and out-of-band conversion artefacts.
    weights=np.r_[np.linspace(.08,.51,5),np.ones(19),.94,.88,.84,.69,.55,.12]
    useful=np.clip((np.maximum(desired[:,None,:],actual)+68.)/33.,.23,1.)
    wt=weights*useful
    adj=np.sum(diff[:,:,3:21]*wt[:,:,3:21],-1)/np.sum(wt[:,:,3:21],-1)
    diff-=adj[:,:,None]
    err=np.sum(np.minimum(23.,abs(diff))*wt,axis=-1)/np.sum(wt,axis=-1)
    cost=np.average(err,axis=0,weights=gains)
    difference=np.average(diff,axis=0,weights=gains)
    correction=ndimage.gaussian_filter1d(difference,1.,axis=-1)
    correction-=np.mean(correction[:,4:18],axis=1,keepdims=True)
    return Match(cost,np.clip(correction,-17.,11.),len(gains))
