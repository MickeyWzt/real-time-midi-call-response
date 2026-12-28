"""Portable offline microphone-to-score transcription. No GPU is required."""
from functools import lru_cache
import numpy as np
from scipy.special import expit
from scipy import signal
from fy.paths import MODELS
from .detection import RATE,HZ,LOW,P,spectrum,detect

FILE=MODELS/'hear07.npz'


def convolve(x,kernel,bias,d):
    t,p,c=x.shape
    matrix,a,b=kernel
    at=(a//2)*d
    ap=b//2
    if a==b==1:return x@matrix+bias
    buf=np.pad(x,((at,at),(ap,ap),(0,0)))
    patches=np.lib.stride_tricks.sliding_window_view(buf,(2*at+1,b),axis=(0,1))
    patches=patches[:,:,:,::d,:].transpose(0,1,3,4,2)
    return (np.ascontiguousarray(patches).reshape(t*p,-1)@matrix+bias).reshape(t,p,-1)


def weight(w):
    out,c,a,b=w.shape
    return np.ascontiguousarray(w.transpose(2,3,1,0).reshape(a*b*c,out)),a,b


class Ear:
    def __init__(self,file=FILE):
        with np.load(file,allow_pickle=False) as f:
            self.cut=float(f['threshold'])
            self.idx=f['bins'].astype(int)
            self.layers={}
            for section in ('near','vote'):
                for j in range(3):
                    k=f'{section}.{j}.'
                    # Fold inference-time batch normalization into convolution.
                    z=k+'1.'
                    scale=f[z+'weight']/np.sqrt(f[z+'running_var']+1.e-5)
                    b=f[z+'bias']-f[z+'running_mean']*scale
                    w=weight(f[k+'0.weight']*scale[:,None,None,None])
                    self.layers[section+str(j)]=(w,b)
            for k in ['local','vote.3']:self.layers[k]=(weight(f[k+'.weight']),f[k+'.bias'])

    def block(self,x):
        t=len(x)
        y=x[:,:,self.idx].reshape(t,2,P,21).transpose(0,2,1,3).reshape(t,P,42)
        for j,d in enumerate((1,1,2)):
            y=convolve(y,*self.layers[f'near{j}'],d)
            y*=expit(y)
        u=convolve(y,*self.layers['local'],1)
        global_info=np.concatenate([u.max(1),u.mean(1)],axis=1)
        z=np.concatenate([y,np.broadcast_to(global_info[:,None,:],(t,P,24))],axis=2)
        for j,d in enumerate((4,6,1)):
            z=convolve(z,*self.layers[f'vote{j}'],d)
            z*=expit(z)
        return expit(convolve(z,*self.layers['vote.3'],1))

    def features(self,x):
        out=[]
        for i in range(0,len(x),192):
            start=max(0,i-20)
            y=self.block(x[start:i+212])
            out.append(y[i-start:i-start+192])
        return np.concatenate(out)

    def hear(self,x,rate):
        if x.ndim!=1 or len(x)<rate//4 or not np.isfinite(x).all():
            raise ValueError('请使用一段清晰的单人吉他录音。')
        fac=int(np.gcd(rate,RATE))
        z=signal.resample_poly(x.astype('f'),RATE//fac,rate//fac)
        f=spectrum(z).astype(np.float16).astype('f')
        return detect(self.features(f),self.cut)


@lru_cache(maxsize=1)
def ear():
    return Ear()


def pulse(events):
    """Fit a beat from the detected notes, without consulting the label file."""
    if len(events)<5:return .52,0.
    t=np.array([e[0] for e in events])
    w=np.array([e[3] for e in events])
    w/=w.sum()
    period=np.arange(.334,.969,.001)
    beat=np.exp((2.j*np.pi/period[:,None])*t[None,:])
    strength=(.51*abs(beat@w)+abs((beat**2)@w)+.26*abs((beat**4)@w)
              -.062*np.abs(np.log2(period/.54)))
    j=int(np.argmax(strength))
    origin=np.angle(beat[j]@w)*period[j]/(2.*np.pi)
    return float(period[j]),float(origin)
