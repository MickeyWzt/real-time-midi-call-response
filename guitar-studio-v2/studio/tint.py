"""Render a learned spectral envelope while retaining the string's natural phase."""
import numpy as np
from functools import lru_cache
from scipy import ndimage,fft
from .partials import view,project,freq,P,TIMES

def guide(stamp,shots,profile):
    if not stamp or profile.drive>.41 or profile.selection not in ('auto','locked',profile.family):return {}
    query_keys={(h.s,h.p,h.gain) for h in shots if not h.motion
                and h.technique not in ('harmonic','pinch-harmonic','palm-mute','dead','snap')}
    if not query_keys:return {}
    asks=sorted(query_keys)
    # The measured register response controls the colour, while each
    # excitation retains its own attack and pressure.
    mid={}
    for s,p,g in asks:mid.setdefault((s,p),[]).append(g)
    pred=project(stamp,[(s,p,float(np.median(g))) for (s,p),g in mid.items()],profile.family)
    return {h:pred[h[:2]] for h in asks}

@lru_cache(16)
def axis(sr,n,support):
    start=int(support*.57)
    return fft.rfftfreq(n,1./sr),np.linspace(1.,0.,support-start)

def kernels(f,delta,sr,n=2048,support=980):
    """Same real cepstrum as imprint.min_phase, parallel across ages."""
    freq,taper=axis(sr,n,support)
    db=np.stack([np.interp(freq,f,row) for row in delta])
    c=fft.irfft(db*(np.log(10.)/20.),n)
    c[:,1:n//2]*=2.
    c[:,n//2+1:]=0.
    h=fft.irfft(np.exp(fft.rfft(c)),n)[:,:support]
    h[:,-len(taper):]*=taper
    return h.astype('f')

def filtered(y,taps,lo,hi):
    # Only the covered part contributes. Include the entire FIR history
    # on the left so the result is still a linear convolution.
    start=max(0,lo-len(taps)+1)
    m=fft.next_fast_len(hi-start+len(taps)-1,real=True)
    a=fft.rfft(y[start:hi],m)
    a*=fft.rfft(taps,m)
    return fft.irfft(a,m,overwrite_x=True)[lo-start:hi-start]

def apply(y,sr,ir):
    n=len(y)
    l=min(n,round(.088*sr)+1)
    r=min(n,max(0,int(.112*sr)-1))
    edge=min(n,round((.112+1./8.9)*sr)+1) if len(ir)==3 else n
    z=np.empty(n,dtype='f')
    for i,(a,b) in enumerate(((0,l),(0,edge),(r,n))[:len(ir)]):
        v=filtered(y,ir[i],a,b)
        low,high=(round(sec*sr) for sec in TIMES[i])
        gain=np.linalg.norm(y[low:high])/max(.00001,np.linalg.norm(v[low-a:high-a]))
        v*=float(np.clip(gain,.26,3.7))
        if i==0:
            z[:l]=v
        elif i==1:
            k=np.clip((.088-np.arange(l,dtype='f')/sr)*17.,0.,1.)
            z[:l]=z[:l]*k+v[:l]*(1.-k)
            z[l:edge]=v[l:]
        else:
            k=np.clip((np.arange(r,edge,dtype='f')/sr-.112)*8.9,0.,1.)
            z[r:edge]=z[r:edge]*(1.-k)+v[:edge-r]*k
            z[edge:]=v[edge-r:]
    return z

def tint(y,sr,shot,estimated,profile):
    if len(y)<.084*sr:return y
    v=view(y,shot.p,sr)
    if v is None:return y
    have,known=v
    want,beta=estimated
    frequency=freq(shot.p)*np.arange(1,P+1)
    allow=frequency<8400.
    f=np.r_[0.,frequency[allow],min(11200.,frequency[allow][-1]+1.8*frequency[0]),11600.]
    delta=ndimage.gaussian_filter1d(want-have,.39,axis=1,mode='nearest')
    # Suppress missing modes rather than manufacture an oscillator.
    reliability=np.clip((have+56.)/20.,.14,1.)*np.clip((8650.-frequency)/3650.,.08,1.)
    delta=np.clip(delta,-18.,15.)*reliability
    sustained=delta[1:2]
    delta=sustained+np.clip(delta-sustained,-8.,8.)
    # There is no useful evidence for the tail of a short or choked hit.
    if not known[2] or shot.hold/sr<.212:delta[2]=delta[1]
    if profile.amp!=0:beta*=.87
    if shot.direction is not None:beta*=.72
    if shot.technique in ('hammer','pull-off'):beta*=.78
    count=3 if known[2] else 2
    db=np.zeros((count,len(f)))
    db[:,1:-2]=delta[:count,allow]*beta
    return apply(y,sr,kernels(f,db,sr))
