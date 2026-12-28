"""A note can lose its fundamental before losing its overtones.

Make a new ringing string from smooth modal controls, without borrowing any
waveform, phase or ambient sound from the performance being studied. The
ordinary guitar provides each onset and its phases, and any release contact.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import signal,fft
from fy.instrument import SR
from duo_lab.tech.nylon import frequency
from .neck import ScoreStrings
from .contact import contact
from .partials import H,K,D,AT,ORDERS,inharmonic,BANDS,CENTER

@lru_cache(maxsize=1)
def friction():
    rng=np.random.default_rng(72181)
    modes=[]
    for a,b in zip(BANDS,BANDS[1:]):
        sos=signal.butter(2,[a,b],fs=SR,btype='bandpass',output='sos')
        x=signal.sosfilt(sos,rng.normal(size=SR*5))
        modes.append((x/np.std(x)).astype('f'))
    return np.stack(modes)


def oscillations(y,f,ratio):
    # Starting phases from our independent instrument only.
    width=min(round(.047*SR),len(y))
    band=fft.rfft(y[:width]*np.hanning(width),8192)
    j=np.minimum(len(band)-1,np.rint(f*ratio*8192/SR).astype(int))
    drift=(f*ratio-j*SR/8192)*width*np.pi/SR
    return np.angle(band[j])+np.pi/2.-drift


def periodic(t,phase,ratio,level,modes,begin):
    # Smooth the *amplitudes*, leaving the carrier phase continuous.
    total=np.zeros(len(t),'f')
    for j,r in enumerate(ratio):
        if np.max(level[:,j])<1.e-5:continue
        gain=np.interp(t,modes,level[:,j]).astype('f')
        phi=(phase*r+begin[j]).astype('f')
        total+=np.sin(phi)*gain
    return total


def digitize(raw,m,spec,rr=0):
    valid=np.isfinite(spec[:,0])&(AT<=m.hold+.003)
    if not valid.any():return raw
    curve=spec[valid]
    f=frequency(m.pitch)
    ratio=ORDERS*inharmonic(f)
    level=10.**(np.clip(curve[:,1:],-104.,-14.)/20.)
    limit=ratio*f
    level[:,:H]*=np.clip((11200.-limit)/1800.,0.,1.)
    knots=AT[valid]
    # Long gaps between late observations should keep decaying naturally.
    if m.hold-knots[-1]>.045:
        d=m.hold-knots[-1]
        slope=np.linspace(15.,42.,H+4)
        level=np.vstack([level,level[-1]*10.**(-d*slope/20.)])
        knots=np.r_[knots,m.hold]
    t=np.arange(len(raw))/SR
    cents=np.clip(curve[:,0],-90.,90.)
    fundamental=f*2.**(np.interp(t,AT[valid],cents)/1200.)
    phase=np.cumsum(fundamental)*(2.*np.pi/SR)
    start=oscillations(raw,f,ratio)
    phased=periodic(t,phase,ratio,level[:,:H]*np.sqrt(2.),knots,start)
    # Finger impact, wound-string friction and air. Distinct sources for
    # consecutive attacks, controlled from the sparse band measurements.
    noise=friction()
    pos=(42787*(rr+1)+18179*m.pitch+round(m.time*SR))%(len(noise[0])-len(t))
    which=int(m.kind not in ('hammer','pull','slide','tap'))
    tip=contact()[m.string,m.pitch,which]
    u=min(len(t),tip.shape[1])
    for j in range(4):
        thickness=(.53,.48,.62,.75)[j]
        colour=np.interp(t,knots,level[:,H+j])*thickness
        # The isolated pluck supplies the microstructure. Air is a very low
        # residual under it and cannot keep sounding above a stopped string.
        limit=np.interp(t,[0.,.03,.09,.25,.6],[.13,.15,.16,.09,.035])
        phased+=colour*noise[j,pos:pos+len(t)]*limit
        phased[:u]+=tip[j,:u]*colour[:u]*1.23
    # Keep the grip from the actual 06 hand, most strongly in the first
    # milliseconds. Its noise floor should not become a new held note.
    first=np.sqrt(np.mean(raw[:2400]**2)+1.e-10)
    desired=np.linalg.norm(level[min(len(knots)-1,1),:H])
    touch=np.clip(desired/first,.17,2.15)
    blend=np.interp(t,[0.,.003,.014,.039,.115,.23],[.91,.75,.38,.17,.064,0.])
    mixed=np.sqrt(1.-blend**2)*phased+touch*blend*raw
    onset=.0028 if m.kind not in ('hammer','pull','slide') else .0065
    mixed*=np.sin(.5*np.pi*np.minimum(1.,t/onset))**2
    # A fretted note can be stopped quickly, without a rectangular gate.
    mute=.068 if m.pitch==(40,45,50,55,59,64)[m.string] else .049
    end=np.interp(t-m.hold,[-.012,.0,.019,mute,.15],[1.,.77,.28,.113,0.])
    mixed*=end
    mixed[-min(140,len(mixed)):]*=np.linspace(1,0,min(140,len(mixed)))
    return mixed.astype('f')


class ModalStrings(ScoreStrings):
    def __init__(self,rows,seed=7):
        super().__init__(seed)
        self.rows=iter(rows)
        friction()
        contact()
    def render(self,m,rr=0,prev=None):
        base=super().render(m,rr,prev)
        return digitize(base,m,next(self.rows),rr)
