"""Future-aware guitar phrasing. CPU implementation of a relative Transformer.

The model fills unknown contacts between known melodic landmarks, a proposed
vertical harmony and the player's earlier gestures. It does not receive the
next interval of a hidden pitch. All input rows are independent measurements.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import softmax,log_softmax,expit
from .language import GAPS,DUR,ENERGY,TIMES

T=48
SPAN=30
HEADS=('tone','class','size','gate','level','lag','up','gap')
SIZES=(SPAN*2+1,12,6,len(DUR),len(ENERGY),len(TIMES),2,len(GAPS))
CUTS=np.cumsum(SIZES)[:-1]
WIDTH=160

def match(x,v):
    return abs(x[...,None]-v).argmin(-1)

def features(p,bass,size,times,length,level,up,beat,chroma,roots,pitched=True,human=True,delta=None):
    """Times and note lengths in beats. The last gap is a loose lower bound."""
    t=np.asarray(times,'d')
    if delta is None:delta=np.clip(np.diff(t,append=t[-1]+max(.5,length[-1])),.10,4.)
    gi=match(delta,GAPS)
    lag=np.clip(delta-GAPS[gi],-.13,.13)
    # Expose grid estimates, never the real offsets at a masked position.
    grid=GAPS[gi]
    pos=np.cumsum(np.r_[0.,grid[:-1]])+t[0]
    out=np.empty((len(t),25),'f')
    out[:,:13]=np.column_stack(np.broadcast_arrays(p,bass,size,pos,gi,
            np.clip(length/np.maximum(.1,delta),.09,2.4),level,up,beat,lag,roots,
            float(pitched),float(human)))
    out[:,13:]=chroma
    return out

def inputs(rows,hidden,missing,ref,vertical=None):
    """Convert a batch of equal-length raw arrays into network inputs.

    hidden masks pitches, counts and expressive attributes. missing hides
    ONLY the proposed pulse interval. Ref is an audible context note.
    """
    b,t,_=rows.shape
    x=np.zeros((b,t,WIDTH),'f')
    i,j=np.ogrid[:b,:t]
    r=ref[:,None].astype('i')
    top=rows[:,:,0].astype('i')-r
    low=rows[:,:,1].astype('i')-r
    voice=~hidden&(rows[:,:,11]>0)
    x[i,j,np.clip(top+SPAN,0,60)]=voice
    x[i,j,61+top%12]=voice
    x[i,j,73+low%12]=voice
    x[i,j,85+np.clip(rows[:,:,2].astype(int)-1,0,5)]=~hidden
    x[i,j,91+rows[:,:,4].astype(int)]=~missing
    keep=np.ones((b,t,1),'f') if vertical is None else vertical[:,:,None]
    x[:,:,105:117]=np.take_along_axis(rows[:,:,13:],(r[:,:,None]+np.arange(12))%12,axis=2)*keep
    root=rows[:,:,10].astype(int)
    x[i,j,117+(root-r)%12]=(root>=0)*keep[:,:,0]
    avg=rows[:,:,8]
    angle=rows[:,:,3]*np.pi
    x[:,:,129:135]=np.stack([np.sin(angle*2),np.cos(angle*2),np.sin(angle),np.cos(angle),
                           np.sin(angle/2),np.cos(angle/2)],-1)
    x[:,:,135]=(avg-.55)*2.
    x[:,:,136]=~hidden
    x[:,:,137]=~missing
    x[:,:,138]=(rows[:,:,5]-.75)*~hidden
    x[:,:,139]=(rows[:,:,6]-1.)*~hidden
    x[:,:,140]=rows[:,:,7]*~hidden
    x[:,:,141]=rows[:,:,9]*~hidden*8.
    x[:,:,142]=top*voice*.0625
    x[:,:,143]=low*voice*.0625
    x[:,:,144]=(r-60)*.0625
    x[:,:,145]=rows[:,:,11]
    x[:,:,146]=rows[:,:,12]
    x[:,:,147]=((rows[:,:,2]>1)&~hidden)
    x[:,:,148]=(GAPS[rows[:,:,4].astype(int)]-.5)*~missing
    # Cyclic interval kernel shares contour information across octaves.
    x[i,j,149+np.clip(top+5,0,10)]=voice
    return x

def norm(x,a,b):
    t=x-x.mean(-1,keepdims=True)
    return (t/np.sqrt((t*t).mean(-1,keepdims=True)+1.e-5))*a+b

def forward(x,w,valid=None):
    b,t,_=x.shape
    z=x@w['iw']+w['ib']
    delta=np.arange(t)[None,:]-np.arange(t)[:,None]+T-1
    n=len([k for k in w if k.endswith('_rel')])
    d=z.shape[-1]
    for k in range(n):
        p=str(k)+'_'
        bias=w[p+'rel'][:,delta]
        h=bias.shape[0]
        y=norm(z,w[p+'a'],w[p+'b'])
        packed=(y@w[p+'q']+w[p+'qb']).reshape(b,t,3,h,d//h)
        q,keys,v=packed.transpose(2,0,3,1,4)
        alpha=(q@keys.swapaxes(2,3))*np.float32((d//h)**-.5)+bias
        if valid is not None:alpha=np.where(valid[:,None,None,:],alpha,-1.e4)
        a=softmax(alpha,-1)@v
        z=z+a.transpose(0,2,1,3).reshape(b,t,d)@w[p+'o']+w[p+'ob']
        y=norm(z,w[p+'c'],w[p+'d'])@w[p+'f']+w[p+'fb']
        z=z+(y*expit(y))@w[p+'g']+w[p+'gb']
    return norm(z,w['na'],w['nb'])@w['out']+w['bias']

@lru_cache(8)
def weights(name='duo'):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(name+'.npz'),allow_pickle=False) as z:
        return dict(z)
