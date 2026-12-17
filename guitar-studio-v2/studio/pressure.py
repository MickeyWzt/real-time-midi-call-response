"""Continuous control of ordinary fretted notes, separate from explicit bends.

The network generates small correlated pitch, level and tone deviations
around a deliberate target. It never has a library of performed contours.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import ndimage
from scipy.special import expit
from .strings import TUNING
from .instrument import ROOT,SR
from .flight import R,H,trace
from .features import change_rate

MODEL='pressure_1'
COUNT=48
SIZE=COUNT*3
PHASE=np.linspace(.0,1.,COUNT,dtype='f')
SCALE=np.asarray([.078,1.38,2.15],'f')
@dataclass(frozen=True)
class Accent:
    scatter:float=.049
    swell:float=.72
    brightness:float=1.47
    count:int=0
    def vector(self):
        return np.array([self.scatter,self.swell,self.brightness],'f')
    def describe(self):
        return dict(reliable_notes=self.count,pitch_sd_cents=round(self.scatter*100,2),
                level_sd_db=round(self.swell,3),treble_sd_db=round(self.brightness,3))

def features(track,start,end,p):
    """Use stable, independently periodic sections. Sustained pitch slides
    and chirps on release do not belong to the normal pressure distribution.
    """
    a=max(0,int(round((start+.014)*R/H)))
    b=min(len(track),int(round((min(end,start+1.56)-.017)*R/H)))
    if b-a<15:return None
    power=track.rms[a:b]
    f=track.pitch[a:b]
    confidence=track.clarity[a:b]
    threshold=max(1.e-5,.071*float(power.max()))
    ok=(power>threshold)&(confidence>.759)&(abs(f-p)<.59)
    idx=np.flatnonzero(ok)
    if len(idx)<max(12,.69*len(f)) or idx[0]>.26*len(f) or idx[-1]<.73*len(f):return None
    if len(idx)>1 and max(np.diff(idx))>max(6,.17*len(f)):return None
    pitch=f[idx].astype(float)
    dev=np.percentile(pitch,[6,94])
    if dev[1]-dev[0]>.515:return None
    data=track.color[a:b]
    bright=np.linalg.norm(data[:,7:],axis=1)/np.maximum(1.e-6,power)
    t=np.arange(len(f))
    steps=np.interp(t,idx,pitch)
    steps=ndimage.median_filter(steps,size=3,mode='nearest')
    steps=ndimage.gaussian_filter1d(steps,1.04,mode='nearest')
    steps-=np.median(steps)
    l=20*np.log10(power.clip(.000001))
    h=20*np.log10(bright.clip(.000001))
    # Isolate modulation around the natural decay of the speaking string.
    def modulation(v):
        v=np.interp(t,idx,v[idx])
        return ndimage.gaussian_filter1d(v,.91)-ndimage.gaussian_filter1d(v,9.)
    q=np.stack((steps,modulation(l),modulation(h)),axis=1)
    q=np.clip(q,-SCALE*3.65,SCALE*3.65)
    return np.stack([np.interp(PHASE*(len(q)-1),t,x) for x in q.T],1).astype('f')

def style(stats):
    a=np.median(stats,axis=0)
    return np.clip(a,[.008,.28,.57],[.13,2.36,3.95]).astype('f')

def measure(y,sr,events):
    valid=[g for g in events[-68:] if len(g.notes)==1 and g.duration>.112 and
           g.articulation not in ('slide-like','bend-like','dead','harmonic','palm-mute')]
    if not valid:return Accent()
    measures=[]
    # Only inspect snippets around single notes. No measured control curve
    # can leave this function, only three robust scalar descriptors.
    for i in np.unique(np.linspace(0,len(valid)-1,min(17,len(valid)),dtype=int)):
        g=valid[i]
        start=max(0,round((g.t-.032)*sr))
        end=min(len(y),round((g.t+min(g.duration,1.56)+.036)*sr))
        curve=trace(change_rate(y[start:end],sr,R))
        q=features(curve,g.t-start/sr,g.t+g.duration-start/sr,g.notes[0])
        if q is not None:measures.append(q.std(0))
    if not measures:return Accent()
    s=style(measures)
    return Accent(*map(float,s),len(measures))

def condition(s,p,duration,effort,family,accent):
    fret=p-TUNING[s]
    basis=np.array([(p-57.)/15.,(s-2.5)/2.5,(fret-5.)/9.,float(fret==0),
        float(fret>=12),np.log(np.clip(duration,.11,1.56)/.33),
        min(1.56,duration),np.clip((effort-1.)*2,-1.47,1.63),
        family=='steel',family=='nylon',family=='electric'],'f')
    return np.r_[basis,np.log(np.clip(accent/SCALE,.09,2.45))].astype('f')

@lru_cache(3)
def weights(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as f:return dict(f)

def flow(y,x,t,w):
    b=np.array([t,t*t,np.sin(t*np.pi),np.cos(t*np.pi),np.sin(t*2*np.pi),np.cos(t*2*np.pi)],'f')
    z=np.concatenate([y,x,np.broadcast_to(b,(len(y),len(b)))],1)
    h=z@w['a']+w['b']
    h*=expit(h)
    for k in range(int(w['layers'].item())):
        z=h@w['w'+str(k)]+w['b'+str(k)]
        h=h+.63*z*expit(z)
    return h@w['c']+w['d']

def sample(x,rng,w,steps=9):
    y=rng.normal(size=(len(x),SIZE)).astype('f')
    for i in range(steps):
        y+=flow(y,x,i/steps,w)/steps
    return (y.reshape(-1,COUNT,3)*w['sigma']+w['mean'])*SCALE

def shape(shots,profile,seed):
    accent=getattr(profile,'pressure',Accent())
    style=accent.vector()
    family=profile.family
    if not accent.count:
        style=np.array([.054,.81,1.39] if family=='electric' else [.039,.75,1.52],'f')
    select=[(j,v) for j,v in enumerate(shots) if v.hold>.104*SR and not v.motion and
            v.technique not in ('palm-mute','harmonic','pinch-harmonic','dead','tremolo')]
    if not select:return {}
    x=np.stack([condition(v.s,v.p,v.hold/SR,v.gain,family,style) for j,v in select])
    rng=np.random.default_rng([int(seed),78591])
    values=sample(x,rng,weights())
    values=ndimage.gaussian_filter1d(values,.84,axis=1,mode='nearest')
    answer={}
    for (idx,shot),q in zip(select,values):
        d=shot.hold/SR
        chord=shot.direction is not None
        pressure=1. if not chord else .64
        wire=float(shot.p>TUNING[shot.s])
        # On an open string, changing hand pressure cannot act like vibrato.
        # Do not amplify noise on weak contacts into an audible pitch shake.
        strength=np.clip((d-.072)*7.75,.31,1.)*(.89+.11*wire)
        q[:,0]-=np.median(q[:,0])
        q[:,0]*=min(1.5,max(.37,(style[0]/max(.008,q[:,0].std()))**.55))
        q[:,0]=np.clip(q[:,0],-.24,.24)*strength*pressure*(.29+.71*wire)
        q[:,1]=np.clip(q[:,1],-3.7,3.4)*.82*strength
        q[:,2]=np.clip(q[:,2],-4.,3.5)*.59*strength
        t=PHASE*min(d,1.56)
        fade=np.interp(t,[0.,min(.048,d*.26),.79*d,d],[.43,1.,1.,.29])
        answer[idx]=(t,q*fade[:,None])
    return answer
