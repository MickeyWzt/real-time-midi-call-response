"""A held shape and a stroke have different boundaries.

Estimate a shape over time while allowing an incomplete last observation.
Time is 100 ms here. Boundaries are refined against the played attacks
before decisions about exchanging the harmony with the partner.
"""
from __future__ import annotations
import numpy as np
from scipy.special import expit,log_softmax,softmax
from . import registers as r,sonority

def sequence(z,b,penalty=5.9,scale=1.25):
    # Uniform duration cost, softened at a heard change. Continuation of
    # the same root with a different quality is possible but costs less.
    p=log_softmax(z/scale,axis=1)
    emission=np.maximum(-4.3,p-p.max(1,keepdims=True))
    root=np.arange(len(p[0]))//r.K
    ids=np.arange(len(root))
    cost=emission[0]
    path=[]
    for i in range(1,len(z)):
        switch=penalty*(1.36-.97*expit(b[i]-.25))
        within=cost.reshape(12,r.K).argmax(1)+np.arange(12)*r.K
        local=within[root]
        far=int(cost.argmax())
        best=np.where(cost[local]-.78*switch>cost[far]-switch,local,far)
        diff=np.where(root[best]==root,.78,1.)*switch
        keep=cost>=cost[best]-diff
        src=np.where(keep,ids,best)
        path.append(src)
        cost=cost[src]+emission[i]-np.where(keep,0.,diff)
    labels=[int(cost.argmax())]
    for link in path[::-1]:labels.append(int(link[labels[-1]]))
    return np.array(labels[::-1])

def refine(chain,z,b):
    """A local re-estimate from the spectral change, not chord certainty.

    A sustained bass can disambiguate a whole chord while its trailing
    harmonic energy biases framewise argmax across the true transition.
    Limit a correction to three frames, keeping every segment nonempty.
    """
    chain=chain.copy()
    cuts=np.r_[0,np.where(np.diff(chain)!=0)[0]+1,len(chain)]
    for i,pos in enumerate(cuts[1:-1],1):
        prev=chain[pos-1];cur=chain[pos]
        left=max(pos-3,cuts[i-1]+2)
        right=min(pos+3,cuts[i+1]-2)
        if right<=left:continue
        gaps=np.clip((z[left:right,prev]-z[left:right,cur])/1.25,-4.,4.)
        advantage=np.r_[0.,np.cumsum(gaps)]
        idx=np.arange(left,right+1)
        prob=b[idx]
        likelihood=advantage+1.21*np.maximum(-3.,prob)-.18*(idx-pos)**2
        best=idx[likelihood.argmax()]
        chain[left:best]=prev
        chain[best:right]=cur
        cuts[i]=best
    return chain

def decode(z,b,offset=0.,penalty=10.2,scale=1.25):
    chain=sequence(z,b,penalty,scale)
    cuts=np.r_[0,np.where(np.diff(chain)!=0)[0]+1,len(chain)]
    prob=softmax(z/1.26,axis=1)
    out=[]
    for a,end in zip(cuts,cuts[1:]):
        root,q=divmod(int(chain[a]),r.K)
        p=prob[a:end].mean(0).reshape(12,r.K)
        out.append(dict(start=round(float(offset+a*.1),4),end=round(float(offset+end*.1),4),
            root=root,quality=sonority.QUAL[q],root_conf=round(float(p[root].sum()),4),
            confidence=round(float(p[root,q]),4),transition=round(float(expit(b[a]-1.1)) if a else 0.,4)))
    return out

def analyze(x,rate,raw,offset):
    if len(raw)<24:return []
    y=x[round(offset*rate):]
    h=r.features(y,rate,raw)
    z,b,_=r.predict(h)
    base=sonority.scores(h[:,:18])
    return decode(.82*z+.18*base,b,offset)
