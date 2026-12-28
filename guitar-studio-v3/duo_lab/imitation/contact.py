"""The attack comes from independent, single string recordings of our guitar."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import signal
from fy.instrument import get_bank,OPEN,SR
from .partials import BANDS
from duo_lab.tech.nylon import frequency

SIZE=round(SR*.143)
BANDPASS=[signal.butter(2,[a,b],fs=SR,btype='bandpass',output='sos') for a,b in zip(BANDS,BANDS[1:])]


def prepare(x,f):
    # Remove the part which stays coherent for several periods. This keeps
    # the short contact, board and fret components at their relative times.
    idx=np.arange(len(x))
    period=SR/f
    vibration=np.zeros(len(x))
    for k,w in zip(range(-3,4),(.08,.14,.18,.2,.18,.14,.08)):
        vibration+=w*np.interp(idx+period*k,idx,x,left=0.,right=0.)
    hit=x-vibration
    hit[:100]*=np.linspace(0.,1.,100)**2
    # Preserve the individual recorded impacts and their relative rhythm.
    bands=[]
    t=idx[:SIZE]/SR
    for j,sos in enumerate(BANDPASS):
        z=signal.sosfilt(sos,hit)[:SIZE]
        power=np.sqrt(np.mean(z[:1104]**2)+1.e-9)
        z=np.clip(z/power,-7.,7.)
        z*=np.exp(-t/(.064 if j<2 else .039))
        z*=np.minimum(1.,np.maximum(0.,(SIZE-1-idx[:SIZE])/1100.))**2
        bands.append(z)
    return np.array(bands,dtype='f')


@lru_cache(maxsize=1)
def contact():
    g=get_bank('nylon')
    result={}
    for s,b in enumerate(OPEN):
        for p in range(b,b+21):
            for kind in (0,1):
                candidates=[k for k in g.info if k[0]==s and k[2]==kind]
                key=min(candidates,key=lambda k:abs(k[1]-p))
                x,rate,_,_,_=g.sample(*key)
                speed=(rate/SR)*2.**((p-key[1]-g.info[key]['cents']*.01)/12.)
                loc=np.flatnonzero(abs(x[:6000])>.083*abs(x[:6000]).max())
                start=max(0,int(loc[0]) - round(rate*.0025)) if len(loc) else 0
                v=np.interp(start+speed*np.arange(SIZE+1500),np.arange(14000),x[:14000])
                result[s,p,kind]=prepare(v,frequency(p))
    return result
