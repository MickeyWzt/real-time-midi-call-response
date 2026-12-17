"""Predict energy remaining on a string before the next physical contact.

One curve per struck string. The right hand only re-excites the strings
it reaches, and a compatible fretted note can continue underneath it.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.special import expit
from .strings import TUNING
from .grips import possible
from .instrument import SR,ROOT

MODEL='string_hold_1'
AGE=np.array([.022,.036,.052,.069,.087,.107,.127,.149,.174,.201,.232,.266,.305,
              .349,.398,.455,.519,.594,.681,.78,.898,1.041,1.22,1.45,1.73,2.06],'f')
M=len(AGE)

def context(gestures,i,s,p,t,hold,level,interval):
    g=gestures[i]
    pick=dict(g.strings)
    first=next(iter(pick));last=list(pick)[-1]
    velocity=level/max(.05,g.gain)
    next_time=gestures[i+1].t-t if i+1<len(gestures) else 1.61
    prior=t-gestures[i-1].t if i else .52
    values=[s/5.,(p-54.)/13.,(p-TUNING[s])*.11,p==TUNING[s],s==first,s==last,
            len(pick)/4.,g.up==True,g.up==False,g.gain,level,velocity,g.spread*28.,
            np.log(max(.019,hold)),np.log(max(.04,g.duration)),(t-g.t)*30.,
            np.log(max(.011,next_time)),np.log(max(.02,prior)),np.log(max(.025,interval)),
            min(1.4,hold/max(.04,interval)),min(1.4,hold/max(.04,next_time)),
            min(1.4,g.duration/max(.04,next_time)),i==len(gestures)-1]
    carried={s:p}
    feasible=True
    stop=max(interval,hold)
    for j in (1,2,3):
        if i+j<len(gestures):
            f=gestures[i+j]
            dt=f.t-t
            q=dict(f.strings)
            match=q.get(s)==p
            same=sum(pick.get(u)==v for u,v in q.items())
            if s in q:
                stop=min(dt,stop)
                feasible=False
            elif feasible:
                if not possible(tuple(sorted({**q,**carried}.items()))) or any(abs(v-p)<=1 for v in q.values()):
                    feasible=False;stop=min(dt,stop)
            values.extend([min(dt,1.9),float(s in q),match,same/max(1,len(q)),
                s<min(q),s>max(q),f.gain,min(1.,len(q)/4.),feasible])
        else:values.extend([1.9,0,0,0,0,0,0,0,0])
    return np.asarray(values,'f'),max(.0,stop)

@lru_cache(2)
def load(name=MODEL):
    with np.load(ROOT/'models'/(name+'.npz')) as z:return dict(z)

def predict(x,model=MODEL):
    w=load(model) if isinstance(model,str) else model
    h=np.clip((x-w['avg'])/w['sd'],-4.,4.)
    for j in range(3):
        h=h@w['w'+str(j)]+w['b'+str(j)]
        if j<2:h*=expit(h)
    # Unit is loss in dB, cumulated at fixed ages. No amplification after
    # a note has died and no step from hard on/off estimates.
    return np.cumsum(np.logaddexp(0.,h)*w['rate'],axis=-1)

def evaluate(gestures,strikes,model=MODEL):
    limit=[];X=[]
    for h in strikes:
        x,f=context(gestures,h.index,h.s,h.p,h.sample/SR,h.hold/SR,h.gain,
                    min(2.36,h.next_contact/SR) if h.next_contact else 2.36)
        X.append(x);limit.append(f)
    result=predict(np.asarray(X,'f'),model)
    return list(zip(result,limit))
