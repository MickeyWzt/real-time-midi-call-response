"""Audio-rate kit and common musical clock. Only memory copies and mixing on the callback."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.signal import butter,sosfilt

STYLES=('straight','funk','bossa','shuffle','waltz','click')

@dataclass(frozen=True)
class Rhythm:
    style:str='straight'
    bpm:int=100
    enabled:bool=False
    volume:float=.38

    def __post_init__(self):
        if self.style not in STYLES or not 40<=self.bpm<=220 or not 0<=self.volume<=1:
            raise ValueError('请选择节奏型，速度范围为 40 至 220 BPM。')

    @classmethod
    def parse(cls,opts):
        if not isinstance(opts,dict):raise ValueError('鼓机设置无效。')
        return cls(str(opts.get('style','straight')),int(opts.get('bpm',100)),
                   opts.get('enabled') is True,float(opts.get('volume',.38)))

    @property
    def beats(self):return 3 if self.style=='waltz' else 4

    @property
    def comp(self):
        # Beat position, role (low bass or compact higher grip), emphasis.
        return {
          'straight':((0,0,1.),(1,1,.78),(2,0,.84),(2.5,1,.62),(3,1,.74)),
          'click':((0,0,1.),(1,1,.8),(2,0,.82),(3,1,.7)),
          'funk':((0,0,1.),(.75,1,.7),(1.5,1,.88),(2,0,.82),(2.75,1,.68),(3.5,1,.78)),
          'bossa':((0,0,.96),(.5,1,.64),(1.5,1,.9),(2,0,.83),(2.5,1,.70),(3.5,1,.79)),
          'shuffle':((0,0,1.),(2/3,1,.52),(1,1,.74),(2,0,.85),(2+2/3,1,.53),(3,1,.79)),
          'waltz':((0,0,1.),(1,1,.80),(2,1,.57))}[self.style]


@lru_cache(3)
def kit(sr):
    """Generate a dry kit with seeded velocity variations, no sample downloads."""
    t=np.arange(round(sr*.53))/sr
    r=np.random.default_rng(7365)
    def osc(hz,fall,tau,decay):
        return np.sin(2*np.pi*(hz*t+fall*tau*(1.-np.exp(-t/tau))))*np.exp(-t/decay)
    def noise(lo,hi,tau):
        z=sosfilt(butter(3,[lo,hi],fs=sr,btype='bandpass',output='sos'),r.standard_normal(len(t)))
        return z*np.exp(-t/tau)/z.std()
    def strike(x,level):
        x*=np.minimum(1.,t*sr/18.)*np.clip((t[-1]-t)/.03,0.,1.)
        return (x*(level/np.max(abs(x)))).astype('f')
    metal=sum(np.sign(np.sin(2*np.pi*f*t)) for f in (3184,4452,5805,7880,10100))*.084
    k=dict(k=osc(52,106,.021,.102)+.19*noise(650,3200,.004),
           s=.62*osc(174,75,.014,.055)+.23*osc(320,77,.012,.038)+.40*noise(1250,10100,.064),
           rim=.69*osc(476,58,.006,.019)+osc(1480,40,.002,.015)+.28*noise(980,6700,.013),
           hat=.30*noise(6800,15300,.029)+metal*np.exp(-t/.022),
           open=.24*noise(5500,14500,.095)+metal*np.exp(-t/.096),
           top=osc(1390,22,.008,.023),tick=osc(904,22,.008,.019))
    return {key:strike(x,level) for (key,x),level in zip(k.items(),(.46,.37,.29,.109,.117,.22,.18))}


def hits(style,bar,beats):
    if style=='click':
        return [(i,'tick' if i else 'top',1.) for i in range(beats)]
    rows=[]
    def hit(at,part,level=1.):rows.append((at,part,level))
    swing=2/3 if style=='shuffle' else .5
    for i in range(beats):
        hit(i,'hat',.96 if i%2==0 else .82)
        hit(i+swing,'open' if i==beats-1 and bar%2 else 'hat',.61 if i%2 else .55)
    if style=='bossa':
        for i in (0,2):
            hit(i,'k',.77)
            hit(i+1.5,'k',.51)
        for i in ((1,2.5) if bar%2 else (0,1.5,3)):hit(i,'rim',.78)
    elif style=='waltz':
        hit(0,'k',.92)
        hit(1,'rim',.77)
        hit(2,'rim',.55)
    else:
        hit(0,'k')
        hit(1,'s',.92)
        hit(3,'s',.98)
        if style=='funk':
            for at in (.75,1.5,2.5):hit(at,'k',.81)
            for at in (.25,1.75,2.25,3.75):hit(at,'hat',.4)
            hit(2.25,'s',.24)
        else:
            hit(2,'k',.92)
            if bar%2:hit(2+swing,'k',.56)
        if bar%2 and style!='funk':hit(3+swing,'s',.22)
    return rows


class Drums:
    def __init__(self,config,sr):
        self.config=config
        self.step=60.*sr/config.bpm
        self.period=self.step*config.beats*2
        self.volume=config.volume
        self.audio=np.zeros(int(np.ceil(self.period))+1,'f')
        if config.enabled:
            bank=kit(sr)
            for bar in (-1,0,1,2):
                for at,key,level in hits(config.style,bar,config.beats):
                    i=round((bar*config.beats+at)*self.step)
                    y=bank[key]
                    a=max(i,0)
                    b=min(i+len(y),len(self.audio))
                    if b>a:self.audio[a:b]+=y[a-i:b-i]*level

    def mix(self,start,out):
        if not self.config.enabled or not self.volume:return
        # Round on the absolute device clock rather than repeating a rounded bar.
        block=int(start//self.period)
        pos=0
        while pos<len(out):
            a=start+pos-round(block*self.period)
            n=min(len(out)-pos,round((block+1)*self.period)-start-pos)
            if n>0:
                out[pos:pos+n]+=self.audio[a:a+n,None]*self.volume
                pos+=n
            block+=1
