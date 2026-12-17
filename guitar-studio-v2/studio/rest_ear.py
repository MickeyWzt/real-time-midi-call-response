"""Listen for motion in a release. Right-edge, causal audio features.

Each column of the temporal stack sees only a prefix of the waveform.
Both short pick noise and slow decay contribute to the probability of a
new contact. A distribution over time, not a permission to play.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import fft,ndimage
from scipy.special import softmax,expit
from .instrument import ROOT
from .features import mono,change_rate
from .next_contact import GRID,BINS

NAME='rest_ear_1'
SR=24000
FRAME=480
CONTEXT=3*FRAME
DEPTH=(1,2,4,8,16,32)
HISTORY=1+2*sum(DEPTH)
EDGES=np.array([0.,62.,96.,124.,154.,193.,233.,283.,336.,395.,460.,546.,656.,786.,942.,
                1130.,1348.,1609.,1923.,2320.,2820.,3440.,4170.,5010.,6000.,7400.,9150.,12000.])
BANDS=len(EDGES)-1

def power(x):
    length=len(x)//FRAME
    y=np.pad(x[:length*FRAME],(CONTEXT-FRAME,0))
    window=np.hanning(CONTEXT).astype('f')
    # The shorter transform increases sensitivity to the string release.
    ix=np.searchsorted(fft.rfftfreq(CONTEXT,1./SR),EDGES[:-1])
    a=np.lib.stride_tricks.sliding_window_view(y,CONTEXT)[::FRAME]
    p=np.empty((length,BANDS+3),'f')
    for start in range(0,len(a),512):
        u=a[start:start+512]
        spec=np.abs(fft.rfft(u*window,axis=1))**2/(np.sum(window**2)*CONTEXT/2)
        bands=np.add.reduceat(spec,ix,axis=1)
        end=u[:,-FRAME:]
        rms=np.mean(end**2,axis=1)
        lift=np.mean(np.diff(end,axis=1)**2,axis=1)
        peak=np.max(abs(end),1)**2
        p[start:start+len(u)]=np.column_stack((bands,rms,lift,peak))
    return p

def features(x):
    if len(x)<FRAME:return np.zeros((0,BANDS+12),'f')
    p=power(x)
    # Exact windowed past maxima. No normalisation over the whole file.
    e=p[:,BANDS]
    cap=ndimage.maximum_filter1d(e,101,origin=50,mode='nearest')+2.e-9
    level=np.clip(np.log((p+1.e-11)/cap[:,None]),-14.,4.)
    low,mid,high=[np.sum(v,axis=1) for v in (p[:,:8],p[:,8:18],p[:,18:BANDS])]
    total=p[:,:BANDS].sum(1)
    def rel(a,b):return np.clip(np.log((a+1.e-10)/(b+1.e-10)),-11.,4.)
    def db(a,d):return rel(a,np.r_[a[:d],a[:-d]])
    extra=[rel(a,total) for a in (low,mid,high)]
    extra+=[db(e,1),db(low,1),db(high,1),db(e,5),db(total,10),rel(p[:,-1],e)]
    return np.column_stack((level,*extra)).astype('f')

@lru_cache(2)
def weights(name=NAME):
    with np.load(ROOT/'models'/(name+'.npz'),allow_pickle=False) as z:return dict(z)

def predict(x,w):
    """Causal dilated residual convolutions with per-time feature scaling."""
    a=np.clip((x-w['mean'])/w['std'],-4.5,4.5)
    a=a@w['inW']+w['inB']
    a*=expit(a)
    for j,d in enumerate(DEPTH):
        f=str(j)
        h=a-a.mean(1,keepdims=True)
        h=h/np.sqrt(np.mean(h*h,1,keepdims=True)+1.e-5)
        h=h*w[f+'G']+w[f+'A']
        full=np.pad(h,((2*d,0),(0,0)))
        k=w[f+'W']
        u=full[:-2*d]@k[0]+full[d:-d]@k[1]+full[2*d:]@k[2]+w[f+'B']
        a=a+u*expit(u)
    return a@w['outW']+w['outB']

def listen(y,sr,end,w=None):
    n=min(len(y),max(0,int(round(end*sr))))
    count=min(265,int(n*50/sr))
    if count<5:return None
    start=n-round(sr*count/50)
    z=change_rate(mono(y[start:n]),sr,SR)
    if len(z)<count*FRAME:z=np.pad(z,(count*FRAME-len(z),0))
    x=features(z[-count*FRAME:])
    return softmax(predict(x,weights() if w is None else w)[-1,:BINS])
