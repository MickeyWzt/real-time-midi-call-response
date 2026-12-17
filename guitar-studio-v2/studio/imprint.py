"""Estimate a guitar's response from measurements, without retaining its audio.

Store a slow, pitch-dependent magnitude envelope and a small number of
timbral/dynamic descriptors. Phase, pick transients, sustained samples and
waveforms come from the installed instrument, never from a player's take.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import fft,signal,ndimage

PARTIALS=np.arange(1,21)
AGES=np.array([.007,.020,.039,.067,.107,.162,.245,.362])
NFFT=4096

@dataclass(frozen=True)
class Fingerprint:
    notes:tuple=()
    attack:tuple=()
    stop:float=0.
    fall:float=0.
    contact:float=0.
    body:float=0.
    def desc(self):
        return dict(pitches=len(self.notes),short_fraction=round(self.stop,3),
                    decay_db=round(self.fall,2),touch=round(self.contact,3))

def harmonics(x,p,sr):
    # Magnitude at partials. Keep physical string inharmonicity at the top
    # of the neck separate from fret and picking-position effects.
    f=440.*2.**((p-69.)/12.)
    y=x[:round(sr*.143)]
    if len(y)<.069*sr or np.max(abs(y),initial=0)<1.e-6:return None
    n=NFFT if sr<=26000 else NFFT*2
    v=abs(fft.rfft(np.hanning(len(y))*y,n))
    w=f*n/sr
    band=np.clip(w*.31,3.,28.)
    at=PARTIALS*w
    # Restrict large gaps at high frequencies to relative windows.
    index=np.rint(at[:,None]+np.linspace(-1.,1.,21)[None,:]*np.minimum(
           .37*w,band+.016*at)[:,None]).astype(int)
    partial=v[np.clip(index,1,len(v)-1)].max(1)
    high=at>n*.44
    partial[high]=0.
    total=np.linalg.norm(partial)
    if total<.20*np.linalg.norm(v)/np.sqrt(max(1,n/len(y))):return None
    return 20*np.log10(np.maximum(partial/max(1.e-9,total),.002))

def envelope(y,sr):
    power=np.r_[0.,np.cumsum(np.square(y),dtype='d')]
    center=AGES*sr
    width=sr*np.minimum(.022,AGES*.78)
    left=np.floor(center-width).astype(int)
    right=np.ceil(center+width).astype(int)
    present=right<=len(y)
    amp=np.zeros(len(left))+np.nan
    a=left[present];b=right[present]
    amp[present]=10.*np.log10(1.e-11+(power[b]-power[a])/(b-a))
    return amp

def imprint(y,sr,events):
    grouped={}
    attacks=[[] for _ in AGES]
    stops=[];falls=[];contacts=[];chord=[]
    events=events[-36:]
    for j,g in enumerate(events):
        if g.duration<.057:continue
        t=max(0,round(sr*g.t))
        z=y[t:t+min(round(g.duration*sr),int(sr*.55))]
        if len(z)<.057*sr:continue
        n=len(g.notes)
        if j+1<len(events):
            gap=events[j+1].t-g.t
            if gap>.12:
                stops.append(float(g.duration<.72*gap and gap-g.duration>.049))
        elif len(y)>t+(g.duration+.105)*sr:
            stops.append(float(g.duration<.30))
        amp=envelope(z,sr)
        peak=max(amp[2],amp[1]) if len(z)<.09*sr else np.mean(amp[2:4])
        if not np.isfinite(peak):continue
        for k,value in enumerate(amp):
            if np.isfinite(value):attacks[k].append(value-peak)
        if np.isfinite(amp[5]):falls.append(peak-amp[5])
        if np.isfinite(amp[0]):contacts.append(float(amp[0]-peak))
        chord.append(n>1)
        if n!=1 or g.articulation in ('slide-like','bend-like','harmonic') or g.duration<.10:continue
        p=g.notes[0]
        partial=harmonics(z[round(.025*sr):],p,sr)
        if partial is not None:
            grouped.setdefault(p,[]).append(partial)
    curves=tuple((int(p),tuple(map(float,np.median(v,0))),len(v)) for p,v in sorted(grouped.items()))
    attack=tuple(float(np.clip(np.median(a),-14.,4.5)) if a else None for a in attacks)
    return Fingerprint(curves,attack,float(np.mean(stops)) if stops else 0.,
          float(np.clip(np.median(falls),-3.,13.)) if falls else 0.,
          float(np.clip(1.+np.median(contacts)/16.,0.,1.)) if contacts else .4,
          float(np.mean(chord)) if chord else 0.)

def min_phase(freq,db,sr,n=4096,support=1190):
    axis=fft.rfftfreq(n,1./sr)
    spectrum=np.interp(axis,freq,db)
    coeff=fft.irfft(spectrum*(np.log(10.)/20.),n)
    coeff[1:n//2]*=2.
    coeff[n//2+1:]=0.
    impulse=fft.irfft(np.exp(fft.rfft(coeff)),n)[:support]
    start=int(support*.57)
    impulse[start:]*=np.linspace(1,0,support-start)
    return impulse.astype('f')

def cross_section(notes,p):
    # Interpolate between neighbouring pitches in both relative partials
    # (similar plucking position) and Hz (the same pickup or cabinet).
    estimates=[];weights=[]
    for q,h,count in notes:
        distance=abs(q-p)
        if distance>8:continue
        ratio=2**((p-q)/12.)
        by_freq=np.interp(PARTIALS*ratio,PARTIALS,h)
        estimates.append(.68*by_freq+.32*np.asarray(h))
        weights.append((min(count,3)**.22)*np.exp(-.61*distance))
    if not weights:return None,0.
    strength=min(1.,float(np.max(weights))**.32)
    return np.average(estimates,axis=0,weights=weights),strength

def retone(y,p,stamp,sr,legato=False):
    if len(y)<.103*sr or not stamp.notes:return y
    wanted,certainty=cross_section(stamp.notes,p)
    if wanted is None:return y
    observed=harmonics(y[round(.025*sr):],p,sr)
    if observed is None:return y
    # Preserve the natural spectral motion. Limit gain on near-absent modes.
    delta=wanted-observed
    delta=ndimage.gaussian_filter1d(delta,.43,mode='nearest')
    f=440.*2.**((p-69.)/12.)*PARTIALS
    delta=np.clip(delta,-20.,np.clip(23.+.40*(observed+24),4.,16.))
    delta*=np.clip((5500.-f)/2000.,0.,1.)
    use=f<6000.
    amount=certainty*(.75 if legato else .89)
    f=np.r_[0.,f[use],min(8500.,f[use][-1]*1.37+300.),11500.]
    db=np.r_[0.,amount*delta[use],0.,0.]
    kernel=min_phase(f,db,sr)
    m=min(len(y),round(sr*.137))
    z=signal.oaconvolve(y,kernel)[:len(y)]
    power=np.linalg.norm(y[:m])/max(.0001,np.linalg.norm(z[:m]))
    z*=float(np.clip(power,.36,3.5))
    return z.astype('f',copy=False)

def contour(y,sr,stamp,stroke,legato,rng):
    # Fit a single slowly varying envelope. Each isolated strike still has
    # the real instrument's attack shape, beating and release.
    if len(y)<.058*sr or not stamp.attack:return y
    actual=envelope(y,sr)
    target=np.array([v if v is not None else np.nan for v in stamp.attack])
    ix=np.isfinite(actual)&np.isfinite(target)
    if ix.sum()<3:return y
    mid=np.mean((target-actual)[2:4]) if ix[3] else target[2]-actual[2]
    if not np.isfinite(mid):return y
    delta=(target-actual-mid)[ix]
    age=AGES[ix]
    amount=.53 if stroke or legato else .78
    if stroke!=bool(stamp.body>.5):amount*=.45
    delta=np.minimum(np.clip(delta,-9.,4.5),np.clip(5.-age*12.,.3,3.))
    if stroke:delta[:2]*=.33
    delta*=amount*rng.uniform(.82,1.05)
    x=np.arange(len(y),dtype='f')/sr
    # Natural damping beyond the measured attack is retained.
    env=np.interp(x,age,10.**(delta/20.)).astype('f')
    return y*env
