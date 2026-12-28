"""Bring a recorded chime's onset into the colour of the finger-picked guitar.

Only the beginning of a *sample* is prepared, before a session starts. Its
ring, tuning, decay and total length are left intact. No filtering of the mix.
"""
from __future__ import annotations
import numpy as np
from scipy import signal
from fy.instrument import SR

TREBLE=signal.butter(3,2600.,fs=SR,btype='highpass',output='sos')
SPLIT=signal.butter(3,1840.,fs=SR,btype='highpass',output='sos')


def db(x):
    return 10.*np.log10(float(np.mean(x*x))+1.e-12)


def soften(x,pitch):
    """Keep more of a dark finger attack or a high natural partial."""
    n=min(len(x),round(.18*SR))
    y=x[:n].astype(float)
    b=round(.075*SR)
    a=round(.015*SR)
    high=signal.sosfilt(TREBLE,y[:b])
    ratio=db(high)-db(y[:b])
    # Preserve some of the chime's natural extra brilliance. Only the
    # outlying fraction above a rising register-dependent ceiling is reduced.
    ceiling=-23.+.165*(pitch-60)
    drop=np.clip(.82*(ratio-ceiling),0.,12.)
    # The contact click can be broad-band, even when the string itself is
    # quiet. Compare with the following vibration of this same string.
    knock=np.clip(.50*(db(y[:a])-db(y[a:b])+.65),0.,2.6)
    if not (drop or knock):return x
    t=np.arange(n)/SR
    fade=np.cos(.5*np.pi*np.clip((t-.048)/.122,0.,1.))**2
    # Estimate the ringing component by matching adjacent cycles of this
    # actual string. A stationary partial agrees across these positions,
    # the short thud and most of the pick noise do not. Zero padding on the
    # left prevents wrapping the end of a sample back into the onset.
    period=SR/(440.*2.**((pitch-69)/12.))
    indices=np.arange(n,dtype=float)
    ring=np.zeros(n)
    for d,w in zip((-2,-1,0,1,2),(.15,.22,.26,.22,.15)):
        ring+=w*np.interp(indices+period*d,indices,y,left=0.,right=0.)
    amount=min(.84,.10+.048*drop+.16*knock)
    y+=(ring-y)*amount*np.cos(.5*np.pi*np.clip((t-.018)/.096,0.,1.))**2
    if drop:
        edge=signal.sosfiltfilt(SPLIT,y)
        y-=(1.-10.**(-drop/20.))*fade*edge
    if knock:
        pulse=np.cos(.5*np.pi*np.minimum(1.,t/.044))**2
        y*=1.-(1.-10.**(-knock/20.))*pulse
    y*=np.sin(.5*np.pi*np.minimum(1.,t/(.002+.004*amount)))**2
    out=x.copy()
    out[:n]=y
    out.flags.writeable=False
    return out
