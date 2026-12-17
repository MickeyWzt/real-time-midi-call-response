"""Low body response when a swept steel-string chord is lifted.

Project a recurring spectral envelope without retaining phases, waveforms,
notes or chord names. Uncertain or sparse single chords cannot assign body
modes. Contact forces are derived only from the new performance.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import signal,fft,ndimage
from .features import mono,change_rate
from . import voiced

RATE=3000
CENTERS=((78,145),(155,245),(246,392))
BINS=430

@dataclass(frozen=True)
class Field:
    modes:tuple=()
    contrast:tuple=()
    stops:int=0
    stability:float=0.
    def describe(self):
        return dict(frequency_hz=[round(f,1) for f,t,q in self.modes],
             time_ms=[round(1000.*t,1) for f,t,q in self.modes],stops=self.stops,trust=round(self.stability,3))

def read(y,sr,v):
    if len(v)<5 or (v[:,4]>=2).sum()<4:return Field()
    # Estimate from the last 16s. Envelopes from many different frets are
    # a better guide than the strength of one note at its own pitch.
    v=v[v[:,0]>=len(y)/sr-16.][-46:]
    if len(v)<5:return Field()
    start=max(0,round((v[0,0]-.1)*sr))
    x=change_rate(mono(y[start:]),sr,RATE)
    if len(x)<RATE*.52 or np.max(abs(x))<.00003:return Field()
    begins=np.rint((v[:,0]-start/sr)*RATE).astype(int)
    good=(begins>=0)&(begins+.085*RATE<len(x))
    if good.sum()<5:return Field()
    v=v[good];begins=begins[good]
    gap=np.diff(begins)/RATE
    indices=np.flatnonzero((gap>.163)&(gap<1.26)&(v[:-1,4]>=2))
    if len(indices)<4:return Field()
    win=round(.096*RATE)
    t=np.stack([begins[indices]+7,begins[indices+1]-win-20],axis=1)
    idx=np.arange(win)[None,None,:]+t[:,:,None]
    batch=x[idx.clip(0,len(x)-1)]
    rms=np.sqrt(np.mean(batch*batch,-1).clip(1.e-10))
    ratio=20.*np.log10(rms[:,1]/rms[:,0])
    stops=(ratio< -5.8)&(ratio> -39.)&(rms[:,0]>.11*rms[:,0].max())
    if stops.sum()<3:return Field()
    # Aggregate the lower quantiles, suppressing fretted partials unique
    # to any one grip. Weight a mode only if audible after a hand lift.
    freq=np.arange(BINS,dtype='f')
    power=abs(fft.rfft(batch[stops]*np.hanning(win).astype('f'),n=RATE,axis=-1)[:,:,:BINS])**2
    tab=power/(power.sum(-1,keepdims=True)+1.e-7)
    heads=np.percentile(tab[:,0],35,axis=0)
    tails=np.percentile(tab[:,1],36,axis=0)
    pooled=ndimage.gaussian_filter1d((heads+.00001)**.35*(tails+.00001)**.65,3.2)
    pooled[:45]=0.
    values=[]
    for low,high in CENTERS:
        pos=int(np.argmax(pooled[low:high])+low)
        ref=pooled[pos]
        ids=np.flatnonzero((abs(freq-pos)<=20)&(pooled>.58*ref))
        if len(ids)<2:return Field()
        center=float(np.average(ids,weights=pooled[ids]))
        prominence=ref/(.00001+np.mean(pooled[low:high]))
        q=float(np.clip((prominence-1.)*.92,.05,1.))
        # A short observation window limits frequency resolution. Retain
        # finite damping even for one prominent ringing string.
        width=float(np.ptp(ids))
        decay=float(np.clip(.94/np.sqrt(max(52.,width**2-14.**2)),.031,.13))
        values.append((center,decay,q))
    t=v[indices[stops]]
    diversity=min(1.,.24+.23*(len(set(t[:,3]))-1)+.12*(len(set(t[:,2]))-1))
    stability=(.50+.50*np.mean([a[2] for a in values]))*diversity*min(1.,stops.sum()/5.)
    return Field(tuple(values),tuple(map(float,np.percentile(ratio[stops],[20,50,80]))),
                 int(stops.sum()),float(stability))

def hear(y,sr,notes):
    if len(notes)<5:return Field()
    return read(y,sr,voiced.events(notes))

def envelope(y,sr):
    n=max(1,sr//250)
    x=mono(y)
    a=x[:len(x)//n*n].reshape(-1,n)
    e=ndimage.uniform_filter1d(np.mean(a*a,1).astype('d'),5).clip(1.e-13)
    return 10.*np.log10(e)

def interventions(y,sr,v,field):
    if not field.modes or len(v)<2 or field.stability<.24:return []
    edb=envelope(y,sr)
    result=[]
    for j in range(len(v)-1):
        t,length,top,low,width,amp,up,spread,conf=v[j]
        if width<2 or v[j+1,0]-t<.148 or conf<.28:continue
        start=float(t);gap=float(v[j+1,0]-t)
        i=int(start*250);k=min(len(edb),round(v[j+1,0]*250))
        if k-i<35 or gap>1.26:continue
        early=edb[i+2:i+min(24,(k-i)//2)]
        late=edb[k-21:k-4]
        attack=float(np.percentile(early,63))
        drop=float(np.percentile(late,54))-attack
        if attack<-78.:continue
        missing=max(.0,float(field.contrast[1])-drop)
        if missing<1.5:continue
        # Avoid turning a long intentional rest into a sustained pedal.
        available=min(gap-.068,float(length))
        if gap-available>.44 or length<.048:continue
        release=max(.049,min(available,.84*gap))
        strength=min(-12.6,max(-26.5,field.contrast[1]-.66))
        strength+=max(-24.,10.*np.log10(max(.002,1.-10.**(-.10*missing))))
        result.append((j,start+release,attack+strength,drop,missing))
    return result

def descriptors(v,field,moves):
    rows=[]
    f,t,q=map(np.asarray,zip(*field.modes))
    for j,at,db,drop,missing in moves:
        g=v[j];space=v[j+1,0]-g[0]
        rows.append(np.r_[np.asarray(field.contrast)/20.,field.stability,min(field.stops/8.,1.),
            (f-[105.,194.,310.])/[32.,43.,74.],t*10.,q,(db-np.median([d[2] for d in moves]))*.1,
            drop/20.,min(2.,missing/11.),(at-g[0])/.37,(v[j+1,0]-at)/.19,np.log(max(.07,space)/.31),
            1.*(g[3]-50.)/13.,(g[2]-64.)/12.,g[4]*.22,g[5],g[6],g[7]*38.,
            abs(v[j+1,3]-g[3])*.13,abs(v[j+1,2]-g[2])*.13,g[8],v[j+1,5]])
    return np.asarray(rows,'f')

def force(y,sr,v,field,seed,gains=None):
    moves=interventions(y,sr,v,field)
    n=int(np.ceil(len(y)*RATE/sr))
    buses=np.zeros((len(CENTERS),n),'f')
    if not moves:return buses,moves
    rng=np.random.default_rng([int(seed),8174])
    for k0,(j,t,db,drop,missing) in enumerate(moves):
        a=round(t*RATE)
        gap=float(v[j+1,0]-t)
        roll=float(v[j,7])
        # Contact moves slightly along the strings on lifting, never in a
        # metronomic simultaneous stack. The first few ms are low pressure.
        for band,(f,decay,u) in enumerate(field.modes):
            k=a+round(RATE*rng.uniform(-.012,.009))
            count=min(round(RATE*.37),n-k)
            if k<0 or count<59:continue
            time=np.arange(count,dtype='f')/RATE
            speed=float(np.clip(.012+.28*roll,.012,.040))
            attack=np.sin(np.minimum(1.,time/speed)*np.pi*.5)**2
            spread=rng.uniform(.90,1.16)
            damp=decay*spread
            mix=.35+.58*u
            phase=rng.uniform(-np.pi,np.pi)
            # Low-order modes driven by a pulse and a shorter diffuse
            # component. The latter represents a small spread in damping.
            r=rng.normal(size=count).astype('f')
            b0,a0=signal.iirpeak(f,max(1.,np.pi*f*decay*.38),fs=RATE)
            other=signal.lfilter(b0,a0,r)
            other/=np.sqrt(np.mean(other*other)+1.e-6)
            base=1.414*np.sin(time*float(2*np.pi*f)+phase)*mix+(1.-mix)*other
            env=attack*np.exp(-time/damp)
            env[-24:]*=np.linspace(1.,0.,24)
            level=float(np.clip(np.exp((gap-.047)/damp),1.1,2.75)*10.**(.05*db))
            gain=gains[k0,band] if gains is not None else 1.
            buses[band,k:k+count]+=(env*base*min(.32,level)*gain).astype('f')
    return buses,moves

def apply(y,sr,v,field,seed,mix=(.72,.79,.30)):
    if not field.modes:return y,0
    buses,moves=force(y,sr,v,field,seed)
    if not moves:return y,0
    add=(np.asarray(mix,'f')@buses)*float(min(1.,field.stability*1.55))
    z=change_rate(add,RATE,sr)[:len(y)]
    return y+(z[:,None] if y.ndim==2 else z),len(moves)
