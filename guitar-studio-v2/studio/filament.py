"""Shared physical units for six independently excited guitar strings.

The synthesis code accepts continuous string controls, never recordings,
clips, lookup identifiers, backing tracks or style-dependent patterns.
"""
from __future__ import annotations
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy import fft,ndimage,signal
from scipy.special import expit
from .strings import TUNING

RATE=24000
HOP=120
STEP=HOP/RATE
LONG=1008
QUICK=264
FFT=2048
K=36
MULT=np.arange(1,K+1,dtype='f')
EDGE=np.array([43,88,135,176,231,304,399,526,690,905,1187,1556,2040,2674,3505,4595,6024,7896,10100,11600],'f')
B=len(EDGE)-1
CENTER=np.sqrt(EDGE[1:]*EDGE[:-1])
BETA=np.array([.000105,.000073,.000056,.000042,.000031,.000023],'f')
FLOOR=-86.
def hz(p):
    return np.float32(440.)*np.exp2((p-69.)/12.)
def db(p):
    return 20.*np.log10(np.maximum(p,.00001))
def undb(p):
    return np.exp(p*np.float32(np.log(10.)/20.))
def partials(p,s):
    f=hz(p)
    fret=p-np.asarray(TUNING)[s]
    b=BETA[s]*np.exp2(np.clip(fret,0,18)/6.)
    return f[...,None]*MULT*np.sqrt(1.+b[...,None]*(MULT**2-1.))

# Rows describe individual physical contacts as
# (onset, stop, string, nominal fret pitch, level dB, edge, direction,
#  width, slide). No time is snapped to a musical subdivision.
def guide(rows,n):
    t=np.arange(n,dtype='f')*STEP
    instructions=[];notes=[];sounding=[];indices=[]
    for s in range(6):
        sub=np.flatnonzero(rows[:,2]==s)
        if not len(sub):
            y=np.array([[1.e5,1.e5+.4,s,TUNING[s],-38.,.06,0.,1.,.0]],'f')
            sub=np.array([-1])
        else:
            sub=sub[np.argsort(rows[sub,0])]
            y=rows[sub]
        j=np.searchsorted(y[:,0],t+.003,side='right')-1
        played=j>=0
        j=j.clip(0)
        prev=(j-1).clip(0)
        nxt=(j+1).clip(max=len(y)-1)
        at,stop,_,pitch,level,edge,direction,num,slide=y[j].T
        before=(j>0)
        age=t-at
        dt=stop-t
        speed=np.maximum(.031,stop-at)
        cut=np.maximum(0.,-dt)
        after=np.searchsorted(y[:,0],t+.003,side='right')
        k=after.clip(max=len(y)-1)
        wait=np.where(after<len(y),y[k,0]-t,2.)
        contact=np.clip(1.+np.minimum(age,.0)/.016,0.,1.)*played
        strength=contact*np.exp(-cut/.128)
        back=np.where(before,at-y[prev,1],2.)
        motion=(pitch-y[prev,3])*before
        # The next pick and the lift have separate clocks. Cross the
        # note boundary without fabricating a new attack on idle strings.
        key=np.where(played,pitch,TUNING[s])
        loud=((level+5.)/12.).clip(-2.43,1.43)
        short=np.clip(wait/.13,0.,1.)
        info=np.column_stack([(key-55.)/13.,(key-TUNING[s])/9.,
           (key==TUNING[s]),loud,(edge-.074)/.066,direction,(num-3.)*.41,slide,
           np.log(speed/.26),np.exp(-abs(age)/.019),np.exp(-abs(age)/.105),
           np.exp(-abs(age)/.46),np.log1p(age.clip(0.)*29.)*.42,
           dt>0.,np.tanh(dt/.027),np.exp(-abs(dt)/.021),
           cut.clip(.0,.43)*4.,np.exp(-cut/.086),strength,
           np.tanh(back/.111),np.exp(-abs(back)/.084),motion/6.,
           short,np.exp(-abs(wait)/.033),np.clip((y[k,4]+5.)/12.,-2.,1.)*(1.-short),
           (y[k,3]-key)*.16*(1.-short),
           np.broadcast_to(np.eye(6,dtype='f')[s]*1.73,(n,6))])
        info[~played,:22]=0.
        info[~played,0]=(TUNING[s]-55.)/13.
        instructions.append(info.clip(-3.5,3.5))
        notes.append(key)
        sounding.append(strength)
        indices.append(np.where(played,sub[j],-1))
    return (np.stack(instructions,1).astype('f'),np.stack(notes,1).astype('f'),
            np.stack(sounding,1).astype('f'),np.stack(indices,1))

def timbre(long,fast):
    # Long and short microphone analysis, relative to the active 93rd
    # percentile. No chord label or absolute pitch given to the style.
    s=db(np.sqrt((undb(long)**2).sum(1)))
    peak=float(np.percentile(s,93.))
    use=s>peak-25.
    if use.sum()<7:return np.zeros(B*3+4,'f')
    a,b=long[use],fast[use]
    rel=a-s[use,None]
    level=np.percentile(rel,[37,83],axis=0)
    transient=np.percentile(b-a,72,axis=0)
    contrast=np.percentile(s[use]-peak,[12,40,70,91])
    return np.r_[level.ravel()/21.,transient/6.,contrast/11.].clip(-4.,4.).astype('f')

MODEL='filament_1'
STEPS=(1,3,9,23)
HARM_BASE=(-15.-21.7*np.log10(MULT)-.58*MULT).astype('f')
NOISE_BASE=np.linspace(-30.,-61.,B,dtype='f')

def geometry(x,p):
    # Keep fret and pitch address distinct. Local smooth positional
    # encoding prevents assigning a hard training label to an unseen note.
    pos=(p-55.)[...,None]
    basis=np.arange(-17,30,2,dtype='f')
    freq=np.exp(-.5*((pos-basis)/1.23)**2)
    return np.concatenate([x,freq],-1).astype('f')

@lru_cache(3)
def weights(name=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'),allow_pickle=False) as f:
        return dict(f)

def prediction(x,style,w=None):
    if w is None:w=weights()
    def layer(h,k):
        return h@w[k+'_w']+w[k+'_b']
    def active(h):
        return h*expit(h)
    def norm(h,k):
        a=h-h.mean(-1,keepdims=True)
        return a/np.sqrt((a*a).mean(-1,keepdims=True)+1.e-5)*w[k+'_w']+w[k+'_b']
    x=((x-w['center'])/w['scale']).clip(-4.,4.)
    style=((style-w['style'])/w['contrast']).clip(-3.8,3.8)
    h=layer(x,'input')+layer(style,'tone')
    for i,d in enumerate(STEPS):
        prefix='b'+str(i)
        a=active(layer(norm(h,prefix+'n'),prefix+'u'))
        shifted=np.pad(a,((d,d),(0,0),(0,0)),mode='edge')
        y=shifted[:-2*d]*w[prefix+'m'][0]+a*w[prefix+'m'][1]+shifted[2*d:]*w[prefix+'m'][2]
        b=active(y+layer(a.mean(1,keepdims=True),prefix+'g'))
        h=h+layer(b,prefix+'o')
    t=norm(h,'out')
    preds=layer(active(t),'harmonics')
    noise=layer(active(layer(np.concatenate((t.mean(1),t.max(1)),1),'air1')),'air2')
    return (HARM_BASE+preds[...,:K]*13.,NOISE_BASE+noise*13.,
           .61*np.tanh(preds[...,K]*.38))
