"""What keeps sounding when the left hand opens.

The spatial filters separate low resonances near the six open strings from
four residual bands. They describe energy, never the phase of a call. A
target is measured only if the following pick has not yet arrived.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import signal,fft
from .features import change_rate,mono
from .strings import TUNING

RATE=12000
N=816
TIME=np.array([.018,.059,.119,.195,.297,.416],dtype='f')
BANDS=10
FREQ=440.*2.**((np.array(TUNING)-69)/12.)
CENTERS=np.asarray([144.,410.,1340.,3460.])
FLOOR=-84.
TINY=.000000002
FAMILY=('electric','steel','nylon')

@dataclass(frozen=True)
class After:
    observations:int=0
    curve:tuple=()
    def describe(self):
        return dict(stops=self.observations,open_db=[round(float(v),1) for v in self.curve[:6]])

@lru_cache(1)
def basis():
    f=fft.rfftfreq(2048,1./RATE)
    # Fractional energy allocation. Other notes can still excite the
    # corresponding resonance, so these are not string classifications.
    delta=np.abs((f[:,None]-FREQ[None,:])/np.array([13.,14.,15.,16.,17.,19.]))
    match=np.exp(-.65*delta**2)
    residual=np.column_stack([np.interp(np.log(f+.1),np.log(CENTERS),v) for v in np.eye(4)])
    residual*=np.maximum(.0,1.-np.sum(match,axis=1))[:,None]
    all_=np.column_stack((match,residual))
    all_/=np.maximum(1.,np.sum(all_,axis=1,keepdims=True))
    all_*=np.clip((f[:,None]-49.)/21.,0.,1.)*np.clip((5620.-f[:,None])/1070.,0.,1.)
    w=np.hanning(N).astype('f')
    return w,(all_*2./(2048*np.sum(w*w))).astype('f')

def analysis(y,sr):
    x=change_rate(mono(y),sr,RATE)
    # Suppress sensor offsets before windowing. Never learn a mains hum
    # or handling rumble as a low, constantly sounding string.
    return signal.sosfilt(signal.butter(2,56.,'highpass',fs=RATE,output='sos'),x).astype('f')

def positions(events,total,amount=.066):
    ids=[];start=[];end=[];span=[]
    for j,g in enumerate(events):
        t=g.t+max((g.duration,*g.string_hold))
        next_=events[j+1].t if j+1<len(events) else total
        if next_-t>=amount and t-g.t>.053 and g.strings:
            ids.append(j);start.append(g.t);end.append(t);span.append(next_-t)
    return np.array(ids,dtype=int),np.array(start),np.array(end),np.array(span)

def frames(x,at):
    win,matrix=basis()
    k=np.rint(np.asarray(at).ravel()*RATE).astype(int)
    i=np.arange(N)-N//2
    y=x[(k[:,None]+i).clip(0,len(x)-1)]
    power=abs(fft.rfft(win*y,2048,axis=1))**2
    return (power@matrix).reshape((*at.shape,BANDS))

def extract(x,events,ids,start,end,span):
    # Three short estimates keep a narrow pick impulse from defining the
    # reference for an entire chord.
    head=start[:,None]+np.minimum([.025,.055,.092],(end-start)[:,None]*.68)
    level=frames(x,head)
    ref=np.sqrt(level.sum(-1).mean(1)+1.e-12)
    body=frames(x,end[:,None]+TIME)
    keep=(span[:,None]>TIME+.031)&(ref[:,None]>.000072)
    db=10.*np.log10(body/np.maximum(1.e-10,ref[:,None,None]**2)+TINY)
    return ref,np.clip(db,FLOOR,7.).astype('f'),keep

def condition(events,ids,family):
    packed=[]
    for j in ids:
        g=events[j];nxt=events[j+1] if j+1<len(events) else None
        s=np.asarray([a for a,_ in g.strings])
        p=np.asarray([b for _,b in g.strings])
        t=np.asarray(TUNING)
        down=np.zeros(6);down[s]=1.
        fret=np.zeros(6);fret[s]=(p-t[s])
        excite=np.exp(-np.abs((p[:,None]-t+6.)%12.-6.)).max(0)
        jump=0.
        if nxt and nxt.strings:
            jump=abs(np.median(fret[s])-np.median([b-t[a] for a,b in nxt.strings]))
        v=[family==f for f in FAMILY]+[
          g.up is True,g.up is False,g.multi,len(s)/6.,g.gain,
          np.log(.05+g.duration),min(.48,g.duration),np.mean(fret[s])*.08,
          (p.min()-52.)*.07,(p.max()-60.)*.07,min(jump,14.)*.1,
          g.articulation=='palm-mute',g.articulation in ('finger','hammer','slide','pull-off')]
        packed.append(np.r_[v,down,fret*.0833,down*(fret==0),excite])
    return np.asarray(packed,'f')

def describe(db,keep):
    # Across the observed breaks rather than across the whole recording.
    # Quiet mutes should still be audible in a loud, busy verse.
    if not len(db) or not keep.any():return After()
    rows=[]
    for t in range(len(TIME)):
        use=keep[:,t]
        if use.any():rows.extend(np.percentile(db[use,t],39.,axis=0).tolist())
        else:rows.extend([FLOOR]*BANDS)
        rows.append(float(np.log1p(use.sum())))
    return After(int(keep[:,0].sum()),tuple(rows))

def inspect(y,sr,events):
    ids,a,b,d=positions(events,len(y)/sr)
    if not len(ids):return After()
    x=analysis(y,sr)
    _,db,keep=extract(x,events,ids[-40:],a[-40:],b[-40:],d[-40:])
    return describe(db,keep)

def combine(x,stamp):
    c=np.array(stamp.curve,'f') if stamp.curve else np.zeros((len(TIME),BANDS+1),'f')
    c=c.reshape(-1,BANDS+1).copy()
    c[:,:BANDS]=np.where(c[:,BANDS:]>0,(c[:,:BANDS]+44.)/17.,0.)
    c[:,BANDS]*=.74
    return np.column_stack((x,np.broadcast_to(c.ravel(),(len(x),c.size)))).astype('f')

@lru_cache(1)
def weights():
    from pathlib import Path
    with np.load(Path(__file__).resolve().parents[1]/'models/lift_1.npz',allow_pickle=False) as f:
        return dict(f)

def infer(x,w):
    from scipy.special import expit
    z=(x-w['x0'])/w['xs']
    for i in range(3):
        z=z@w['w'+str(i)]+w['b'+str(i)]
        if i!=2:z=z*expit(z)
    return z.reshape(len(z),3,len(TIME),BANDS)*w['ys']+w['y0']
