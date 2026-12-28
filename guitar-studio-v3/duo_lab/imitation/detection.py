"""Training and runtime use the same microphone and peak decoding."""
from functools import lru_cache
import numpy as np
from scipy import fft,signal

RATE=12000
HZ=100
LOW=40
HIGH=84
P=HIGH-LOW+1
N=288
F0=24-1/3

@lru_cache(maxsize=3)
def bins(size):
    f=440*2**((F0+np.arange(N)/3-69)/12)*size/RATE
    # The sixth partial of the top notes can exceed Nyquist. Treat these
    # positions as unobserved instead of extrapolating the last two bins.
    valid=f<=size//2
    at=np.minimum(size//2-1,np.floor(f).astype(int))
    return at,np.minimum(1.,f-at).astype('f'),valid


def resolution(x,width,size):
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,width//2),width)[::RATE//HZ]
    window=np.hanning(width).astype('f')
    a,w,valid=bins(size)
    out=np.empty((len(frames),N),'f')
    for j in range(0,len(frames),320):
        spec=abs(fft.rfft(frames[j:j+320]*window,n=size,axis=-1))*(2./window.sum())
        out[j:j+320]=(spec[:,a]*(1.-w)+spec[:,a+1]*w)*valid
    assert np.isfinite(out).all() and np.min(out)>=0.
    return out


def spectrum(x):
    hi=signal.sosfilt(signal.butter(2,61.,fs=RATE,btype='highpass',output='sos'),x).astype('f')
    z=np.stack([resolution(hi,1536,4096),resolution(hi,504,2048)],axis=1)
    peak=np.quantile(z,.999)
    # Gain invariant. Retain the attack spectrum under a stronger sustained note.
    return (np.log1p((z/max(peak,1.e-6))*248.)*.44-.65).astype('f')


def detect(logits,threshold=.45,release=.32):
    """Independent pitch onsets and gates, resolving one attack per fret."""
    o=logits[:,:,0]
    f=logits[:,:,1]
    notes=[]
    # Per-pitch peak suppression. Short ornaments are permitted across notes.
    from scipy.ndimage import maximum_filter1d
    valid=(o>=threshold)&(o==maximum_filter1d(o,9,axis=0))
    gaps={}
    for a,k in zip(*np.where(valid)):
        a=int(a)
        k=int(k)
        if not np.any(f[a:min(a+9,len(f)),k]>release):continue
        end=min(len(f),a+240)
        b=a+3
        while b+2<end and max(f[b,k],f[b+1,k],f[b+2,k])>=release:
            if b>=a+5 and valid[b,k]:break
            b+=1
        if b-a<4:continue
        if k in gaps and a-gaps[k]<6:continue
        gaps[k]=a
        notes.append((a/HZ,k+LOW,(b-a)/HZ,float(o[a,k])))
    return notes
