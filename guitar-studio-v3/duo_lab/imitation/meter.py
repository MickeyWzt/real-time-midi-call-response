"""Matched performance measurements and independent spectrogram validation.

Only the fitting pass calls 'targets' on a reference. Evaluation below also
looks between note centres, including silence. It never aligns individual
events in the rendering with dynamic time warping.
"""
from __future__ import annotations
import numpy as np
from scipy import signal,fft
from fy.instrument import SR
from .controls import B,N,A,RATIO,REGIONS,SIZE

def db(x):
    return 10*np.log10(np.maximum(x,1.e-12))


def envelope(x,l,r):
    cs=np.r_[0.,np.cumsum(np.square(x),dtype=float)]
    return read_level(cs,l,r)


def read_level(cs,l,r):
    i=np.clip(np.rint(l*SR).astype(int),0,len(cs)-2)
    j=np.maximum(i+1,np.minimum(len(cs)-1,np.rint(r*SR).astype(int)))
    return db((cs[j]-cs[i])/(j-i))


def bands(x,t,frequency):
    win=3840
    index=np.rint(t*SR).astype(int)
    y=np.pad(x,(0,win*4))
    w=np.lib.stride_tricks.sliding_window_view(y,win)[index].copy()
    w[:,:192]*=np.sin(np.linspace(0,np.pi/2,192))**2
    w[:,-240:]*=np.cos(np.linspace(0,np.pi/2,240))**2
    v=np.square(np.abs(fft.rfft(w,4096)))
    edges=np.r_[0.,(RATIO[1:]+RATIO[:-1])*.5,145.]
    upper=12000.
    hz=np.minimum(edges[None,:]*frequency[:,None],upper)
    ids=np.rint(hz*(4096/SR)).astype(int)
    cs=np.cumsum(np.pad(v,((0,0),(1,0))),axis=1,dtype=float)
    mass=np.diff(np.take_along_axis(cs,ids,axis=1),axis=1)
    ratio=mass/(1.e-9+mass.sum(1,keepdims=True))
    levels=db(np.maximum(1.6e-5,ratio))
    return np.where(np.diff(hz,axis=1)>25.,levels,np.nan)


def targets(x,notes):
    t=np.array([q.time for q in notes])
    h=np.array([q.hold for q in notes])
    f=440.*2**((np.array([q.pitch for q in notes])-69.)/12.)
    next_t=np.r_[t[1:],len(x)/SR]
    other=np.r_[1.,np.diff(t)]
    free=next_t-t
    cs=np.r_[0.,np.cumsum(np.square(x),dtype=float)]
    val=np.column_stack([read_level(cs,t+a,t+b) for a,b in REGIONS])
    ok=(free>.074)&(other>.052)&(h>.058)
    reference=val[:,1].copy()
    center=np.median(reference[ok]) if ok.any() else np.median(reference)
    out=np.zeros((len(t),SIZE))
    for k,(a,b) in enumerate(REGIONS):
        valid=(free>=b+.003)&(h>=b-.01)
        level=val[:,k]-reference if k!=1 else reference-center
        out[:,k]=np.where(valid,level,np.nan)
    for j,(a,b) in enumerate(((.0,.033),(.042,.106))):
        stop=read_level(cs,t+h+a,t+h+b)
        prev=read_level(cs,t+h-.057,t+h-.012)
        out[:,N+j]=np.where((h>.113)&(free>h+b+.006)&(prev>center-26),stop-prev,np.nan)
    for k,offset in enumerate((0.,.089)):
        q=bands(x,t+offset,f)
        valid=(free>=offset+.065)&(h>=offset+.061)
        out[:,A+B*k:A+B*(k+1)]=np.where(valid[:,None],q,np.nan)
    stable=(other>.045)&(free>.057)&(reference>center-23.)
    out[~stable]=np.nan
    return out


def residual(human,output):
    diff=human-output
    # Hold a late change close to the attack's slope in a short note.
    diff[:,A+B:]=np.where(np.isfinite(diff[:,A+B:]),diff[:,A+B:],diff[:,A:A+B]*.77)
    return diff


def scalar(x):
    return round(float(x),5)


def compare_rows(actual,pred):
    raw=actual-pred
    values=[]
    for label,region in [('accent',1),('pluck',0),('ring',slice(2,N)),('lift',slice(N,A)),
                         ('attack_colour',slice(A,A+B)),('ring_colour',slice(A+B,None))]:
        x=raw[:,region]
        mask=np.isfinite(x)
        if label.endswith('colour'):
            mask&=(actual[:,region]>-39.)|(pred[:,region]>-39.)
        values.append((label,scalar(np.mean(abs(x[mask]))) if mask.any() else None))
    return dict(values)


def sound(x):
    """Independent full-track features. No labelled onsets or fret data."""
    length=len(x)//480
    x=x[:length*480]
    loud=db((x.reshape(-1,480)**2).mean(1))
    # Global calibration by the 85th percentile of all 10 ms frames.
    above=float(np.percentile(loud,85.))
    env=loud-above
    y=signal.resample_poly(x,1,2)
    width=1440
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,width//2),width)[::240][:length]
    v=np.abs(fft.rfft(frames*np.hanning(width).astype('f'),2048))**2
    ids=np.unique(np.rint(np.geomspace(60.,10600.,57)*2048/24000).astype(int))
    mass=np.cumsum(v,axis=1,dtype=float)
    z=np.maximum(0.,np.diff(mass[:,ids],axis=1))
    bands=db(z/(z.sum(axis=1,keepdims=True)+1.e-9))
    normal=np.maximum(-54.,bands+env[:,None])
    return env,normal


def compare_full(a,b):
    n=min(len(a[0]),len(b[0]))
    ref,refspec=[x[:n] for x in a]
    out,outspec=[x[:n] for x in b]
    valid=ref>-24.
    cells=valid[:,None]&((refspec>-48.)|(outspec>-48.))
    small=np.maximum(-36.,ref)
    guess=np.maximum(-36.,out)
    shape=np.mean(abs(refspec[cells]-outspec[cells])) if cells.any() else 0.
    return dict(contour=scalar(np.mean(abs(small[valid]-guess[valid]))),
                spectral=scalar(shape),complete=scalar(np.mean(abs(small-guess))),
                correlation=scalar(np.corrcoef(small,guess)[0,1]))


def mean(rows):
    result={}
    for key in rows[0]:
        v=[d[key] for d in rows if d[key] is not None]
        result[key]=scalar(np.mean(v)) if v else None
    return result
