"""String colour and within-line emphasis. No signal buffering on stage."""
from __future__ import annotations
from math import cos,pi
from functools import lru_cache
from collections import deque
from dataclasses import replace
import numpy as np
from scipy import signal
from fy.instrument import OPEN,SR
from fy.paths import MODELS
from .position import position

FILE=MODELS/'emphasis06.npz'
SHELF=signal.butter(3,1850,btype='highpass',fs=SR,output='sos')

def energy(x):
    return np.sqrt(float(np.mean(x*x))+1.e-12)

def round_tip(wave,pitch):
    """Reduce unusually sharp attacks without low-passing the instrument.

    Done once during preloading. A single natural high E can have 18 dB more
    energy above 2.6 kHz than either neighbour on the same string. Keep some
    contrast. Only tame the outlier's early partials, not its resonant tail.
    """
    n=min(len(wave),int(.318*SR))
    tip=signal.sosfiltfilt(SHELF,wave[:n])
    brightness=20*np.log10(energy(tip[:2160])/energy(wave[:7200]))
    limit=-26.8+.34*(pitch-64.)
    amount=min(15.,.84*max(0.,brightness-limit-1.5))
    if amount<=0:return wave
    mix=1.-10**(-amount/20.)
    t=np.arange(n)/SR
    width=.74+.26*np.exp(-t/.081)
    tail=np.minimum(1.,(n-1-np.arange(n))/(SR*.096))
    result=wave.copy()
    result[:n]-=mix*tip*width*(.5-.5*np.cos(tail*np.pi))
    return result

def design(n,phase,beat,past):
    last=past[-1] if past else n
    prev=past[-2] if len(past)>1 else last
    first=not past or n.time-last.time>1.20
    gap=min(1.35,n.time-last.time if past else 1.45)
    step=n.pitch-last.pitch
    a=last.pitch-prev.pitch
    delta=min(10,abs(step))
    old=last.pitch-OPEN[last.string]
    fret=n.pitch-OPEN[n.string]
    same=n.string==last.string and not first
    attached=not first and gap<last.hold+.05
    jump=abs(fret-old)
    reg=(n.pitch-65.)/12.
    p=2*pi*phase
    return np.asarray([
        first,cos(p),cos(p*2),gap,gap<.18,gap>.48,gap>beat,gap/beat,
        n.hold<.22,n.hold>.49,min(1.,n.hold),np.log(.08+n.hold),
        min(1.65,n.hold/beat),min(3.,n.hold/max(.1,gap)),delta,
        step==0,step>0,step<0,delta>=5,step*a>0,step*a<0,n.pitch==prev.pitch,
        reg,reg**2,fret==0,fret>8,fret<4,abs(n.string-last.string),
        min(jump,7),same,attached,same*attached,same*(step>0),same*(step<0),
        same*(step==0),attached*(delta<=2),attached*same*(step>0),
        attached*same*(step<0),gap*same,gap*reg,reg*same,cos(p)*same,
        cos(p)*min(gap,.55),min(1.,last.hold),min(1.,last.time-prev.time)
    ],float)

class Expression:
    def __init__(self):
        with np.load(FILE,allow_pickle=False) as f:
            self.mu=f['mu']
            self.sd=f['sd']
            self.w=f['w']
            self.b=f['b']
            self.use=f['enable']

    def estimate(self,n,c,past):
        x=design(n,c.phase,c.beat,past)
        return (np.clip((x-self.mu)/self.sd,-3.6,3.6)@self.w+self.b)*self.use

@lru_cache(maxsize=1)
def expression():
    return Expression()

class Line:
    """Keep the right hand's weight across a short group of melody notes."""
    def __init__(self):
        self.frets=position()
        self.emphasis=expression()
        self.past=deque(maxlen=3)
        self.previous_db=None
        self.slope=0.
        self.center=None

    def clear(self):
        self.past.clear()
        self.previous_db=None
        self.slope=0.
        self.center=None

    def decide(self,n,lower,c,when,debug):
        if c.taking or self.past and when-self.past[-1].time>1.5:
            self.clear()
        n=self.frets.arrange(n,when,self.past,lower)
        n=replace(n,time=when)
        if c.taking or c.uncertain:
            self.previous_db=None
            return n
        accent,_=self.emphasis.estimate(n,c,self.past)
        # The score already carries a dynamic. Preserve it, but avoid
        # isolated loud/quiet alternation unrelated to the contour.
        solo=c.role=='solo'
        # In a busy duet the proposed notes can all be longer than a
        # guitarist's average. Compare accents within the current phrase.
        if self.center is None:self.center=.4 if solo else 1.3
        rise=accent-self.center
        self.center+=.18*rise
        base=20*np.log10(n.velocity/.45)
        db=base
        dt=when-self.past[-1].time if self.past else 5.
        if self.previous_db is not None and dt<1.15:
            blend=(.10 if solo else .27)*min(1.,(1.26-dt)/.45)
            delta=np.clip(self.previous_db-base,-6.5,6.5)
            db+=blend*delta
            if len(self.past)>1:
                d=n.pitch-self.past[-1].pitch
                before=self.past[-1].pitch-self.past[-2].pitch
                # Taper reversals, let a climb take a little more weight.
                self.slope=.51*self.slope+np.clip(.112*d,-.42,.43)
                if before*d<0:self.slope*=.38
                db+=self.slope
        else:
            self.slope=0.
        if self.past:
            db+=(.39 if solo else .38)*np.clip(rise,-3.8,2.95)
        if not solo:
            # A quiet phrase in the observed input should remain quiet.
            db+=np.clip(.17*c.peer_db,-1.45,.62)
            if c.crowded:
                db-=.29*max(0.,base+.45)
                db=min(db,base+np.clip(.46-.25*base,.0,1.26))
        if c.cadence:db-=.58
        db=base+float(np.clip(db-base,-2.75,1.95))
        self.previous_db=float(db)
        debug['expression_db']=round(float(db-base),3)
        return replace(n,velocity=float(np.clip(.45*10**(db/20),.094,.78)))
