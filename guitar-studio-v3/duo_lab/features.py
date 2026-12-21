from fy.ear import SR
from scipy import signal,fft,ndimage
import numpy as np
def db(a):
    return 20*np.log10(np.maximum(a,1e-10))

def attacks(x):
    # Independent offline attack envelope with a 10 ms hop.
    y=signal.resample_poly(x,1,4)
    w=np.hanning(1320)
    z=np.lib.stride_tricks.sliding_window_view(y,len(w))[::120]
    m=abs(fft.rfft(z*w,2048))[:,12:900]
    q=np.log1p(m/max(1.e-10,np.percentile(m,99.95)*.035))
    flux=np.maximum(0,q[2:]-q[:-2]).mean(1)
    flux=ndimage.gaussian_filter1d(flux,.8)
    th=np.percentile(flux,95)
    peaks=signal.find_peaks(flux,height=.27*th,distance=10,prominence=.19*th)[0]
    return flux,peaks


def levels(x):
    n=len(x)//480
    return db(np.sqrt(np.mean(x[:480*n].reshape(n,480)**2,axis=1)))


def region(x):
    # Only trim the export surrounds. Never delete rests within the example.
    a=levels(x)
    threshold=min(np.percentile(a,95)-10,max(np.median(a[4:39])+10,np.percentile(a,95)-23))
    hit=np.flatnonzero(np.convolve((a>threshold).astype(float),np.ones(8),'valid')>=5)
    if len(hit)<40:raise ValueError('No active passage')
    return float((hit[0]+3)/100),float((hit[-1]+5)/100)


def extract(x,start,stop):
    env=levels(x)
    flux,peaks=attacks(x)
    times=peaks/100+.065
    keep=(times>=start-.065)&(times<stop)
    times=times[keep]
    indices=np.rint(times*100).astype(int)
    if len(indices)<4:raise ValueError('Too few gestures')
    # One spectral peak for a brush. A second pluck may still mask the first.
    rise=np.array([np.percentile(env[k:k+9],80) for k in indices])
    rel=rise-np.median(rise)
    pre=np.array([np.median(env[max(k-6,0):max(k-1,1)]) for k in indices])
    gaps=np.diff(times)
    drop=np.clip(rise[:-1]-pre[1:],0,30)
    timed=[dict(t=round(float(t),3),accent=round(float(np.clip(a,-15,12)),2),
                drop=round(float(drop[j]),2) if j<len(drop) and gaps[j]>=.16 else None)
           for j,(t,a) in enumerate(zip(times,rel))]
    return timed
