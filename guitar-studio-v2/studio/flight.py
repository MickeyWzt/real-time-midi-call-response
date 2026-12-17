"""Sub-semitone trajectory and contact evidence at 5 ms resolution.

Use two-sided normalized autocorrelation for periodicity, spectral peaks
for the cue to a new right-hand attack, and the same clock for all strings.
This representation is shared by the offline bank builder and the live ear.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import signal,fft

R=12000
H=60
N=540
F=1024
LO=8
HI=179
WINDOW=np.hanning(N).astype('f')
HP=signal.butter(2,49,'highpass',fs=R,output='sos')
PARTS=np.array([1,2,3,4,5,6,7,8])
GRID=np.array([1,8,12,17,23,31,41,54,71,94,124,163,214,281,369])
def parabolic(table,p):
    i=np.arange(len(p))
    left,mid,right=table[i,p-1],table[i,p],table[i,p+1]
    amp=np.maximum(1.e-6,2*mid-left-right)
    return np.clip((right-left)*.5/amp,-.5,.5)

@dataclass(frozen=True)
class Track:
    pitch:np.ndarray
    clarity:np.ndarray
    rms:np.ndarray
    rise:np.ndarray
    color:np.ndarray
    partial:np.ndarray
    def __len__(self):return len(self.pitch)
    def section(self,start,end):
        idx=slice(max(0,round(start*R/H)),max(1,round(end*R/H)))
        return Track(*(k[idx] for k in vars(self).values()))
    def stable(self):
        return (self.clarity>.69)&(self.rms>max(float(np.max(self.rms,initial=.0))*.073,.00001))

def trace(y):
    y=signal.sosfilt(HP,np.asarray(y,'f')).astype('f')
    x=np.pad(y,(N//2,N//2))
    frames=np.lib.stride_tricks.sliding_window_view(x,N)[::H]
    if len(frames)>1250:
        results=[block(frames[i:i+1150]) for i in range(0,len(frames),1150)]
        return Track(*(np.concatenate([getattr(k,name) for k in results]) for name in vars(results[0])))
    return block(frames)

def block(x):
    # McLeod-style *unwindowed* normalized square difference, including
    # both energy terms when the note is decaying. A short Hann window in
    # this particular step would bias the low strings towards high octaves.
    z=fft.rfft(x,F,axis=1)
    cross=fft.irfft(z.real**2+z.imag**2,F,axis=1)[:,:HI+2]
    power=np.cumsum(x*x,axis=1)
    rms=np.sqrt(np.maximum(power[:,-1]/N,1.e-16))
    lag=np.arange(0,HI+2)
    energy=power[:,N-1-lag]+power[:,-1:]-np.column_stack([np.zeros(len(x),'f'),power[:,:HI+1]])
    c=np.clip(cross*2./np.maximum(energy,1.e-10),-1.,1.)
    # Prefer the earliest well-supported period among its multiples.
    peaks=(c[:,1:-1]>c[:,:-2])&(c[:,1:-1]>=c[:,2:])
    score=np.where(peaks,c[:,1:-1],-2.)
    score[:,:LO-1]=-2.
    best=np.max(score,axis=1)
    good=(score>=np.maximum(.30,best*.888)[:,None])
    step=np.where(good.any(1),np.argmax(good,axis=1),np.argmax(score,axis=1))+1
    tau=step+parabolic(c,step)
    quality=c[np.arange(len(step)),step]
    quality=np.where((best>.10)&(rms>1.e-6),quality,0.)
    midi=69.+12.*np.log2((R/440.)/tau)
    # A harmonic-resolved local parabolic estimate stabilizes high notes
    # with few samples per cycle. Do not mix unrelated chord components.
    mag=abs(fft.rfft(x*WINDOW,F,axis=1))
    f=F/tau
    idx=np.rint(f[:,None]*PARTS).astype(int)
    harmonic=(idx>3)&(idx<497)
    k=np.clip(idx,3,500)
    i=np.arange(len(x))[:,None]
    offset=np.argmax(mag[i[:,:,None],k[:,:,None]+np.arange(-2,3)],axis=-1)-2
    k+=offset
    a=mag[i,k-1];b=mag[i,k];d=mag[i,k+1]
    shift=np.clip((d-a)*.5/np.maximum(1.e-7,2*b-a-d),-.5,.5)
    ratio=(k+shift)/(f[:,None]*PARTS)
    mask=harmonic&(abs(ratio-1.)<.034)
    w=b*mask*np.sqrt(PARTS)
    improve=np.sum(w*(ratio-1.),1)/np.maximum(1.e-8,w.sum(1))
    midi+=12.*np.log2(1.+np.clip(improve,-.021,.021)*np.clip((midi-62.)/27.,0,.81))
    # Onset, body and partial balance. Keep units independent of input gain.
    relative=(b*harmonic)/(np.linalg.norm(mag[:,4:],axis=1,keepdims=True)+1.e-8)
    color=np.sqrt(np.add.reduceat(mag*mag,GRID,axis=1))
    incident=np.maximum(.0,np.diff(np.sqrt(mag),axis=0,prepend=np.zeros((1,mag.shape[1]),'f')))
    rise=np.stack([np.sum(incident[:,a:b],axis=1) for a,b in ((3,43),(43,172),(172,512))],axis=1)
    return Track(midi.astype('f'),np.maximum(quality,0).astype('f'),rms,rise,color,relative)

def pitch_of_note(wave,string,sr=48000):
    """Find pitch on a known string. Reject missing / out-of-range candidates."""
    from .strings import TUNING
    from .features import change_rate
    curve=trace(change_rate(wave[:int(sr*.54)],sr,R))
    v=curve.stable()
    allowed=(curve.pitch>TUNING[string]-.8)&(curve.pitch<TUNING[string]+22.8)
    ids=np.flatnonzero(v&allowed)
    if len(ids)<4:return None,None
    take=curve.pitch[ids[2:36]]
    key=int(np.round(np.median(take)))
    return key,round(float(np.median((take-key)*100)),1)
