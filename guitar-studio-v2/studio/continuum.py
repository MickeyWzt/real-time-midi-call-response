"""Causal continuation with explicit attention to earlier melodic movements.

A state after movement j sees the performed prefix, generated notes through
j and *only* timing to the right. In addition to writing freely the model
can develop an earlier interval at the current register, or return to a
tone it has already played. Longer literal copies are excluded by the
subsequent phrase comparison. No audio or phrase database is consulted.
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit,softmax
from . import partner as p,spans

MODEL='continuum_1'
H=p.H
F=p.F
K=p.K
R=p.R
J=p.J
WIDTH=144
SIZE=32
SIZES=(K,12,J*2+1,3,SIZE,SIZE,SIZE,SIZE,3,3,5)
CUTS=np.cumsum(SIZES)[:-1]

def condition(z,valid,shift=0.,reference=None):
    """Fixed timing, hand and phrase features. Performance detail (including
    future bass, articulation and force) never crosses the prediction edge.
    """
    b,t=valid.shape
    i,j=np.ogrid[:b,:t]
    history=valid&(j<H)
    seen=history&(j!=H-1)
    c=history*((j>=H-8)*.64+1.)
    ref=np.rint((c*z[:,:,0]).sum(1)/c.sum(1).clip(1)+shift).astype('i')
    if reference is not None:ref=np.asarray(reference,dtype='i')
    gap=z[:,:,3].clip(.043,3.55).copy()
    log=np.log(gap)
    center=(log*seen).sum(1)/np.maximum(1,seen.sum(1))
    log[:,H-1]=center
    average=np.exp(center)
    gap[:,H-1]=average
    left=valid.sum(1)-history.sum(1)
    bass=(z[:,:,1].astype('i')-ref[:,None])%12
    x=np.zeros((b,t,WIDTH),'f')
    x[i,j,86+bass]=history&(z[:,:,2]>=2)
    x[i,j,98+(z[:,:,2].astype('i')-1).clip(0,3)]=history
    x[:,:,102]=np.log(z[:,:,4].clip(.116,2.6))*seen
    x[:,:,103]=np.log(z[:,:,5].clip(.13,2.15))*history
    x[:,:,104]=history
    x[:,:,105]=valid&(j>=H)
    x[:,:,106]=((ref[:,None]-60)/15.).clip(-1.47,1.47)
    x[:,:,107]=(j-H+1)/18.
    x[:,:,108]=np.clip((j-H+1)/left[:,None].clip(1),-.6,1.)
    x[:,:,109]=np.log2(average[:,None]/.27)
    x[:,:,110]=(j==H-1)
    x[:,:,111]=(j==H+left[:,None]-2)
    x[:,:,112]=left[:,None]/22.
    duration=(gap*(valid&(j>=H))).sum(1)
    x[:,:,113]=np.clip(np.log(duration[:,None].clip(.096,30.)/4.),-2.,2.)
    clock=(gap*valid).cumsum(1)
    clock-=clock[:,H-1:H].copy()
    x[:,:,114]=np.clip(clock/3.9,-2.,2.)
    # Compare the timing of the next movement to earlier steps. A clipped
    # span cannot wrap around at the artificial boundary.
    scaled=(log-center[:,None])*np.log2(np.e)
    for offset,h in enumerate((-1,0,1,2,3)):
        back=j+h
        address=back.clip(0,t-1)
        present=valid[i,address]&(back==address)
        value=scaled[i,address].clip(-2.45,2.45)
        x[:,:,115+offset*3]=present*value
        x[:,:,116+offset*3]=present*(value<-.35)
        x[:,:,117+offset*3]=present*(value>.39)
    angle=2*np.pi*clock[:,:,None]/average[:,None,None]*np.array([1.,.5,.25,.125])
    x[:,:,130:134]=np.sin(angle)
    x[:,:,134:138]=np.cos(angle)
    x[:,:,138]=(np.abs(scaled)<.16)
    x[:,:,139]=np.clip((duration[:,None]-clock)/2.5,-1.,2.)
    x[:,:,140]=np.log2(gap/.284).clip(-2.6,2.6)
    x[:,:,141]=seen
    x*=valid[:,:,None]
    pitch=(np.rint(z[:,:,0]).astype('i')-ref[:,None]+R).clip(0,K-1)
    return x,pitch,ref

def add_notes(x,pitch,valid):
    b,t=valid.shape
    i,j=np.ogrid[:b,:t]
    prev=valid&np.roll(valid,1,1)&(j>0)
    step=pitch-np.roll(pitch,1,1)
    x[i,j,pitch]=valid
    x[i,j,41+(pitch-R)%12]=valid
    x[i,j,53+step.clip(-J,J)+J]=prev
    x[:,:,142]=(pitch-R)*.071*valid
    x[:,:,143]=np.sign(step)*prev
    return x

def inputs(z,valid,shift=0.,reference=None):
    x,c,r=condition(z,valid,shift,reference)
    return add_notes(x,c,valid),c,r

class Decoder:
    """Cache every layer and both melodic attention memories. Bounded to
    one phrase; each candidate time plan carries independent state.
    """
    def __init__(self,valid,w=None):
        self.w=w if w is not None else spans.weights(MODEL)
        self.n,self.t=valid.shape
        if self.t>spans.T:raise ValueError('phrase too long')
        self.valid=np.asarray(valid,bool)
        self.layers=sum(k.endswith('_rel') for k in self.w)
        self.d=self.w['iw'].shape[1]
        self.h=self.w['0_rel'].shape[0]
        self.at=0
        self.cache=np.zeros((self.layers,2,self.n,self.h,self.t,self.d//self.h),'f')
        self.keys=np.zeros((2,self.n,self.t,SIZE),'f')
        j=np.arange(self.t)
        rel=j[None,:]-j[:,None]
        self.block=(rel>0)[None]|~self.valid[:,None,:]
        self.relative=rel+spans.T-1
        self.mem=self.valid&np.roll(self.valid,1,1)&(j>0)
        self.mask=self.mem[:,None,:]&(rel<=0)[None]
        self.bias=np.stack([self.w[str(k)+'_rel'][:,self.relative] for k in range(self.layers)])

    def project(self,x):
        w=self.w
        a=self.at;b=a+x.shape[1]
        if b>self.t:raise ValueError('cache exhausted')
        z=x@w['iw']+w['ib']
        for k in range(self.layers):
            prefix=str(k)+'_'
            y=spans.norm(z,w[prefix+'a'],w[prefix+'b'])
            q,key,val=(y@w[prefix+'q']+w[prefix+'qb']).reshape(
                       self.n,b-a,3,self.h,self.d//self.h).transpose(2,0,3,1,4)
            cache=self.cache[k]
            cache[0,:,:,a:b]=key;cache[1,:,:,a:b]=val
            alpha=(q@cache[0,:,:,:b].swapaxes(2,3))*np.float32((self.d//self.h)**-.5)
            alpha+=self.bias[k,:,a:b,:b]
            alpha=np.where(self.block[:,None,a:b,:b],np.float32(-1.e4),alpha)
            layer=softmax(alpha,-1)@cache[1,:,:,:b]
            # A left-padding row has no legal key. A softmax over all
            # masked positions otherwise reads an average of future data.
            layer*=self.valid[:,None,a:b,None]
            z=z+layer.transpose(0,2,1,3).reshape(self.n,b-a,self.d)@w[prefix+'o']+w[prefix+'ob']
            y=spans.norm(z,w[prefix+'c'],w[prefix+'d'])@w[prefix+'f']+w[prefix+'fb']
            z=z+(y*expit(y))@w[prefix+'g']+w[prefix+'gb']
        self.at=b
        return spans.norm(z,w['na'],w['nb'])@w['out']+w['bias']

    def step(self,x,pitch,*,last=False,direct=False):
        a=self.at
        out=self.project(x)
        b=self.at
        raw,deg,step,mix,q1,k1,q2,k2,*_=np.split(out,CUTS,axis=-1)
        self.keys[0,:,a:b]=k1;self.keys[1,:,a:b]=k2
        if last and b-a>1:
            a=b-1
            raw,deg,step,mix,q1,q2=[c[:,-1:] for c in (raw,deg,step,mix,q1,q2)]
        code=pitch[:,a:b,None]
        df=np.arange(K)-code
        free=raw+deg[:,:,p.U%12]+np.take_along_axis(step,(df+J).clip(0,2*J),axis=-1)
        free-=np.float32(.60)*np.maximum(abs(df)-J,0).astype('f')
        direct_prob=softmax(free,-1)
        if direct:return direct_prob,None
        movement=pitch[:,:b]-np.roll(pitch[:,:b],1,1)
        offset=(np.arange(self.n*(b-a))*K).reshape(self.n,b-a,1)
        def attend(q,k,where):
            weight=(q@self.keys[k,:,:b].swapaxes(1,2))*np.float32(SIZE**-.5)
            ok=self.mask[:,a:b,:b]&(where>=0)&(where<K)
            weight=np.where(ok,weight,np.float32(-1.e4))
            w=softmax(weight,-1)*ok
            index=offset+where.clip(0,K-1)
            total=np.bincount(index.ravel(),weights=w.ravel(),minlength=free.size)
            return total.reshape(free.shape).astype('f'),ok.any(-1)
        move,g1=attend(q1,0,code+movement[:,None,:])
        note,g2=attend(q2,1,pitch[:,None,:b])
        gate=softmax(np.stack((mix[:,:,0],np.where(g1,mix[:,:,1],-1.e4),
                         np.where(g2,mix[:,:,2],-1.e4)),-1),-1)
        return gate[:,:,:1]*direct_prob+gate[:,:,1:2]*move+gate[:,:,2:]*note,gate

def write(x,c,v,w,rng,*,adjust=None,direct=False,temperature=1.):
    """Ancestral playback. Discard any pitch content after the boundary.
    The optional function receives an (index,previous code,raw log p)
    triple and can weigh physically available tones and planned landings.
    """
    n,length=v.shape
    decoder=Decoder(v,w)
    pitch=c.copy()
    pitch[:,H:]=R
    fixed=x.copy()
    fixed[:,H:,:86]=0.
    fixed[:,H:,142:144]=0.
    base=np.arange(n)
    noise=rng.gumbel(size=(length-H,n,K)).astype('f')
    trace=[];mix=[]
    for k in range(H-1,length-1):
        view=fixed[:,:H] if k==H-1 else fixed[:,k:k+1]
        prob,gate=decoder.step(view,pitch,last=True,direct=direct)
        raw=np.log(prob[:,0].clip(1.e-12))
        prev=pitch[:,k]
        step=k-H+1
        z=adjust(step,prev,raw) if adjust is not None else raw
        choice=np.argmax(z/temperature+noise[step],axis=1)
        trace.append(raw[base,choice])
        if gate is not None:mix.append(gate[:,0])
        j=k+1
        pitch[:,j]=choice
        fixed[base,j,choice]=1.
        fixed[base,j,41+(choice-R)%12]=1.
        fixed[base,j,53+(choice-prev).clip(-J,J)+J]=1.
        fixed[:,j,142]=(choice-R)*.071
        fixed[:,j,143]=np.sign(choice-prev)
        fixed[:,j]*=v[:,j,None]
    return pitch[:,H:],np.stack(trace,1),np.stack(mix,1) if mix else None
