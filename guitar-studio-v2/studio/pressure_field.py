"""Connect a played steel-string part to a microphone pressure field."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from . import radiation as m
from .features import change_rate,mono

def listen(x,rate):
    a=change_rate(mono(x[-15*rate:]),rate,m.RATE)
    if len(a)<.29*m.RATE:return ()
    return tuple(map(float,m.stats(m.bands(m.analysis(a)))))

def plan(wave,x,c,w):
    output=m.predict(x,c,w)
    energy=output[:,-1].clip(-85.,9.)
    # The gain residual dimension learns the broadband envelope. The
    # sum of predicted partials cannot exceed that envelope arbitrarily.
    db=output[:,:m.SIZE].clip(-101.,9.)
    head=output[:,m.SIZE:-1].clip(-99.,11.)
    ps=m.power_db((m.amp(db)**2).sum(1))
    db+=np.clip(energy-ps,-8.,7.)[:,None]*.66
    # Allow real energy when a player lifts a finger. Prevent a
    # non-playing track or the leading silence from acquiring music.
    actual=m.power_db(m.bands(wave).sum(-1))
    actual-=np.percentile(actual,93.)
    shelter=ndimage.maximum_filter1d(actual,17,origin=6,mode='constant',cval=-99.)
    mask=np.maximum((shelter+51.)/23.,.0).clip(.0,1.)
    excess=(energy-np.maximum(shelter+11.,-40.)).clip(.0,52.)
    offset=-.96*excess-(1.-mask)*17.
    db+=offset[:,None]
    head+=offset[:,None]
    return db,head

def attack(y,dry,moves,amount):
    """Retain sub-note changes faster than the control prediction.
    Extract their pressure envelope, not a second phase-delayed note.
    """
    desired=m.power_db(m.windows(dry).sum(1))
    level=m.power_db(m.windows(y).sum(1))
    def transient(x):
        return ndimage.gaussian_filter1d(x,.88)-ndimage.gaussian_filter1d(x,4.6)
    limit=np.percentile(desired,93.)-33.
    activity=np.clip((desired-limit)/18.,.0,1.)
    # Apply a short, localized force envelope after each true contact.
    led=np.zeros(len(level),'f')
    np.maximum.at(led,np.rint(moves[:,0]/m.FRAME).astype('i').clip(0,len(led)-1),
               np.clip(moves[:,4]*1.72,.35,1.))
    led=ndimage.maximum_filter1d(led,10,origin=3)
    carry=ndimage.gaussian_filter1d(led,2.26)
    change=transient(desired)-.63*transient(level)
    lift=np.clip(change,-3.74,4.42)*amount*(.34+.66*activity)*(.43+.79*carry)
    y=y*m.amp(np.interp(np.arange(len(y)),np.arange(len(level))*m.STEP,lift).astype('f'))
    return y

def filterbank(dry,moves,style,*,w=None,seed=0,amount=.90,fill=.79,fine=.57,loops=0,stamp=None,depth=.87,pulse=0.,contact=.0):
    if not len(moves) or np.max(abs(dry),initial=.0)<1.e-7:return np.zeros_like(dry)
    if w is None:w=m.model()
    x,_,wave=m.prepare(dry,moves)
    c=np.array(style,'f') if len(style) else w['center']
    db,head=plan(wave,x,c,w)
    if stamp is not None:
        from . import patina
        db=patina.shade(db,stamp,depth)
    y=m.radiate(wave,len(dry),db,head,amount=amount,seed=seed,
                fill=fill,loops=loops,fine=fine)
    if stamp is not None and pulse:y=patina.pluck(y,stamp,pulse)
    if contact:y=attack(y,dry,moves,contact)
    # No energy before a real contact, or when the string has been
    # silent for a full analysis window. Acoustic tails are added later.
    start=max(0,round(float(moves[:,0].min())*m.RATE))
    y[:start]=0.
    z=min(45,len(y)-start)
    if z>0:y[start:start+z]*=np.linspace(0.,1.,z)
    level=m.windows(dry).sum(1)
    peaks=ndimage.maximum_filter1d(level,23,origin=7)
    gate=((m.power_db(peaks)+84.)/23.).clip(0.,1.)
    y*=np.interp(np.arange(len(y)),np.arange(len(level))*m.STEP,gate).astype('f')
    return y

def normalized(y):
    return y*float(.1/max(np.percentile(np.sqrt(m.windows(y).sum(1)),93.),1.e-7))
