"""A gesture-level conditional flow for whole-phrase timing and articulation.

The next phrase is modelled as one object. Coordinates include the *time
to the next movement* and *how long each vibration lives* separately.
A gap can be held, released or occupied by a linked flurry of short notes.
No recorded phrases are read or selected at inference.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import softmax,expit

PAST=18
FUTURE=20
Z=7
HEADS=4
LAYERS=4
MODEL='rhythm_1'

def series(h,gap,beat):
    """Rows of continuous performance information, no pitch-class labels.
    h columns: onset, sounding length, accent, top, width, up/down, bottom.
    """
    t,d,a,p,w,u,b=np.moveaxis(h,-1,0)
    dt=gap.clip(.05,3.6)
    diff=np.diff(p,axis=1,prepend=p[:,:1])
    low=np.diff(b,axis=1,prepend=b[:,:1])
    # Interval coordinates are bounded; a very wide leap should not
    # overwhelm the gradient for a 3 dB accent.
    return np.stack([np.log(dt/beat)/.87+.77,
             np.log((d.clip(.031,3.2)/dt).clip(.062,1.42))/.65+.58,
             np.log(a.clip(.25,1.88))*3.22,np.arcsinh(diff*.34),
             np.log(w.clip(1.,6.))*1.38-.67,np.arcsinh(low*.28),
             np.arcsinh((p-b)*.12)-.44],axis=-1).astype('f')

def condition(prev,mask,beat,length,count):
    """Create the observed and requested performance. Shapes B x T x C."""
    t,d,amp,p,w,up,base=np.moveaxis(prev,-1,0)
    # The time from the last heard attack to our answer is not fed in.
    # That gap is a decision by the live system, never a training feature.
    gap=np.diff(t,axis=1,append=t[:,-1:]+beat*.62)
    x=series(prev,gap,beat)
    x[:,-1,:2]=0.
    alive=mask.sum(1)[:,None]
    x[np.arange(len(x)),x.shape[1]-alive[:,0],3]=0.
    x[np.arange(len(x)),x.shape[1]-alive[:,0],5]=0.
    phase=(t-t[:,-1:])/beat
    logd=np.log(d.clip(.031,3.2)/beat)
    side=np.stack([logd*.82+.51,np.sin(phase*6.283185),np.cos(phase*6.283185),
            np.sin(phase*3.141593),np.cos(phase*3.141593),np.exp(np.minimum(0.,phase)*.48),
            (p-59.)*.065,(p-p[:,-1:])*.113,up,np.broadcast_to(np.arange(1-PAST,1)*.095,t.shape),
            (phase==0.)*1.],axis=-1).astype('f')
    x=np.concatenate((x,side),axis=-1)*mask[:,:,None]
    def average(z):return (z*mask).sum(1,keepdims=True)/alive
    def sd(z):return np.sqrt(average((z-average(z))**2))
    gaps=np.log(gap.clip(.05,3.6)/beat)
    gates=np.log((d/gap.clip(.05,3.6)).clip(.08,1.4))
    mean=length/count
    # Desired size, density and style are conditions. The first two also
    # have to be available from the caller, without hearing any continuation.
    style=np.concatenate([np.log(beat/.52)*2.4,np.log(mean/.54)*1.7,
           np.log(length/5.35),np.log(count/9.),np.log(alive/9.),
           average(gaps),sd(gaps)*1.7-.6,average(gates),sd(gates)*1.7-.6,
           average(logd),sd(logd),average(w>1.5)*1.8-.9,sd(w)*.6,
           sd(p)*.21,sd(amp)*3.,average(amp)-1.,
           (p[:,-1:]-average(p))*.16,average(np.abs(up)),average(np.abs(x[:,:,3])),
           (gaps*mask).max(1,keepdims=True),np.minimum(0.,gaps*mask).min(1,keepdims=True)],1)
    return x.astype('f'),style.clip(-3.,3.).astype('f')

def position(count):
    i=np.arange(FUTURE)[None,:]
    step=i/np.maximum(1,count-1)
    end=count-i-1
    return np.stack([np.sin(step*np.pi),np.cos(step*np.pi),np.sin(step*6.283185),
        np.cos(step*6.283185),step*2.-1.,np.broadcast_to(i*.085-1.,end.shape),end*.085-1.,
        np.broadcast_to(i==0,end.shape),end==0,end==1,
        np.broadcast_to(i%2,end.shape),np.broadcast_to(np.sin(i*1.570796),end.shape),
        np.broadcast_to(np.cos(i*1.570796),end.shape)],2).astype('f')

@lru_cache(2)
def weights(model=MODEL):
    with np.load(Path(__file__).resolve().parents[1]/'models'/(model+'.npz'),allow_pickle=False) as f:
        return dict(f)

def linear(x,w,k):return x@w[k+'w']+w[k+'b']

def rms(x,scale):
    return (x/np.sqrt((x*x).mean(-1,keepdims=True)+np.float32(1.e-5)))*scale

def separate(a):
    return a.reshape(*a.shape[:2],HEADS,-1).transpose(0,2,1,3)

def attend(q,k,v,mask):
    a=(q@k.swapaxes(2,3))*np.float32(q.shape[-1]**-.5)
    a=np.where(mask[:,None,None,:],a,np.float32(-1.e5))
    z=(softmax(a,axis=-1)@v).transpose(0,2,1,3)
    return z.reshape(z.shape[0],z.shape[1],-1)

def setup(x,valid,style,count,w):
    f=position(count)
    past=linear(x,w,'past')
    style=linear(style,w,'style')
    style=linear(style*expit(style),w,'second')
    active=(np.arange(FUTURE)[None,:]<count)
    future=linear(f,w,'position')
    history=[]
    for i in range(LAYERS):
        key=str(i)
        b=rms(past,w[key+'h'])
        kv=np.split(linear(b,w,key+'mem'),2,axis=-1)
        history.append(tuple(separate(a) for a in kv))
    return style[:,None,:]+future,active,history,valid

def velocity(z,t,prepared,w):
    static,active,mem,valid=prepared
    phi=w['freq']*np.float32(t)
    u=np.concatenate([np.sin(phi),np.cos(phi)])
    u=linear(u,w,'time')
    y=linear(z,w,'latent')+static+linear(u*expit(u),w,'clock')
    for i in range(LAYERS):
        k=str(i)
        main=rms(y,w[k+'a'])
        q,key,v,cross=map(separate,np.split(linear(main,w,k+'attn'),4,axis=-1))
        a=attend(q,key,v,active)
        b=attend(cross,*mem[i],valid)
        y+=linear(np.concatenate((a,b),axis=-1),w,k+'out')
        p,g=np.split(linear(rms(y,w[k+'b']),w,k+'ff'),2,axis=-1)
        y+=linear(expit(g)*g*p,w,k+'ret')
    return linear(rms(y,w['end']),w,'delta')
