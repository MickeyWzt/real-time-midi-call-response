"""Causal string rendering. All sample reads happen at load time.

The nylon sustain and the noise/shape of the hand are separate. The primary
fingerboard pitch is always the requested sounding pitch. For a slide or a
bend, source is the pitch *before* the motion, for a hammer/pull it is the
previous pitch on the same string.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from fy.instrument import Pluck, SR, OPEN, Strings, voice, preload
from fy.paths import ASSETS
from .nylon import nylon, colour
from .chime import soften
from .repeat import model as repeat_model, target

NOISE=('kick','rim','knock','slap','dead')
LINK=('hammer','pull','slide','tap')
GRID=np.arange(41)/40
# Reuse the index ramps; most renderings use under one second.
RAMP=np.arange(3*SR,dtype='f')

@dataclass(frozen=True)
class Finger(Pluck):
    kind: str='pick'
    source: int=0
    depth: float=1.
    take: int=0
    tint: float=0.

    def __post_init__(self):
        super().__post_init__()
        base=OPEN[self.string]
        if self.kind in LINK+('bend',):
            if not base<=self.source<=base+20 or self.pitch==self.source:
                raise ValueError('no playable source for '+self.kind)
            d=self.pitch-self.source
            if (self.kind in ('hammer','tap') and d<0 or self.kind=='pull' and d>0
                    or self.kind in ('hammer','pull') and abs(d)>4
                    or self.kind=='slide' and min(self.pitch,self.source)==base
                    or self.kind=='bend' and (self.source<=base or not 1<=d<=2)):
                raise ValueError('impossible transition')
        if self.kind=='natural' and self.pitch-base not in (12,19):
            raise ValueError('unavailable natural harmonic')
        if self.kind=='artificial' and self.pitch-base<13:
            raise ValueError('artificial harmonic needs fretted octave')
        if not .025<=self.hold<=2.45 or not .15<=self.depth<=2.0:
            raise ValueError('duration or strength out of range')

    @property
    def pressed(self):
        # A chime can keep ringing after the finger has left the node.
        if self.kind in NOISE+('natural','tap'):return 0
        if self.kind=='artificial':return self.pitch-OPEN[self.string]-12
        if self.kind=='bend':return self.source-OPEN[self.string]
        return self.pitch-OPEN[self.string]

def finger(n,kind='pick',source=0,depth=1.,**changes):
    # Don't combine the old fixed vibrato with a new left hand action.
    m=replace(n,**changes)
    return Finger(m.time,m.string,m.pitch,m.velocity,m.hold,(),kind,source,depth)

def ramp(n):
    return RAMP[:n] if n<=len(RAMP) else np.arange(n,dtype='f')

def rms(y):
    return float(np.sqrt(np.mean(y*y)+1.e-12))

def fade_in(n):
    return np.sin(ramp(n)*(np.pi/2/max(1,n-1)))**2

def env(y,hold,tail=.10,attack=.001):
    n=min(len(y),round(hold*SR))
    k=min(len(y)-n,round(tail*SR))
    z=y[:n+k]
    if k:z[n:]*=fade_in(k)[::-1]
    m=min(len(z),round(attack*SR))
    if m:z[:m]*=fade_in(m)
    return z

class Material:
    def __init__(self,*,soften_chimes=True):
        self.curves={}
        self.groups=defaultdict(dict)
        self.noise=defaultdict(list)
        with np.load(ASSETS/'touch06.npz',allow_pickle=False) as z:
            for name in z.files:
                if name.startswith('shape_'):
                    self.curves[name[6:]]=z[name].astype(float)
                    continue
                tag,s,p,t=name.split('-')
                y=z[name].astype('f')/32768.
                window=3600 if tag in ('mute','snap','hammer','pull') else 6000
                y*=.094/max(.055,rms(y[:window]))
                y.flags.writeable=False
                if tag in NOISE+('rub',):
                    self.noise[tag].append(y)
                else:
                    self.groups[tag][int(s),int(p),int(t)]=y
        # Lookups are tiny and fully resolved before the audio stream opens.
        self.map={}
        for tag,group in self.groups.items():
            if tag=='chime' and soften_chimes:
                group={key:soften(x,key[1]) for key,x in group.items()}
            for s,base in enumerate(OPEN):
                for pitch in range(base,base+21):
                    for layer in sorted({k[2] for k in group}):
                        s0,p0,l0=min(group,key=lambda k:(
                            10*abs(k[1]-pitch)+3*abs(k[0]-s)+abs(k[2]-layer), k))
                        self.map[tag,s,pitch,layer]=(group[s0,p0,l0],p0)

    def hit(self,tag,s,p,layer,count):
        if tag in self.noise:
            waves=self.noise[tag]
            return waves[count%len(waves)]
        x,p0=self.map[tag,s,p,layer]
        if p0==p:return x
        speed=2**((p-p0)/12.)
        n=round((len(x)-1)/speed)
        return np.interp(ramp(n)*speed,ramp(len(x)),x).astype('f')

    def gesture(self,mode,s,p,delta,rng):
        # Same design and ordering as motion_1 in the archived training run.
        fret=p-OPEN[s]
        dist=np.clip(abs(delta)-1.,0.,9.)
        sign=np.sign(delta)
        register=np.clip((p-62.)/14.,-1.5,1.5)
        wire=(s-2.5)/2.5
        x=np.asarray([1.,wire,register,(fret-9.)/11.,sign,sign*wire,
            min(dist,1.),np.log1p(dist),sign*min(dist,1.),dist*.25,
            float(s<3),max(register,0.),float(fret<4),sign*register])
        w=self.curves
        mu=x@w[mode+'_fit']
        basis=w[mode+'_basis']
        pose=mu+.37*np.clip(rng.normal(size=len(basis)),-1.85,1.85)@basis
        return np.clip(pose,w[mode+'_low'],w[mode+'_high'])

@lru_cache(maxsize=1)
def material():
    return Material()

def contour(note,rng):
    """Time, semitone offset and gain in dB, at ca. 4 ms spacing."""
    mode=note.kind
    s,p=note.string,note.pitch
    duration=note.hold
    t=np.linspace(0.,duration,max(16,int(duration*250)+1))
    delta=p-note.source if mode in ('bend','slide') else 0
    m=material().gesture(mode,s,note.source if delta else p,delta,rng)
    pitch,amp,_=m[5:].reshape(3,41)
    if delta:
        # Constrain the learned inflection to the chosen musical endpoints.
        width=min(duration*.62,float(np.clip(m[2],.055,.22)))
        begin=min(.19*duration,.056) if mode=='bend' else 0.
        if mode=='bend':width=min(duration*.55,width*1.33)
        q=np.clip((t-begin)/width,0.,1.)
        rise=pitch-np.linspace(pitch[0],pitch[-1]-1.,41)
        travel=np.interp(q,GRID,np.clip(rise,-.014,1.026))
        shift=(travel-1.)*delta
        gain=np.clip(np.interp(q,GRID,amp),-5.,3.)*np.sin(q*np.pi)*.69
        if mode=='bend':
            rest=np.maximum(0.,t-begin-width)
            shift+=.058*np.sin(rest*32.)*np.minimum(1.,rest*5.)
    elif mode=='vibrato':
        width=float(np.clip(m[2],.145,.30))
        start=min(.31*duration,float(np.clip(m[1]*.53,.095,.245)))
        divisions=int(duration/.12)+3
        grid=np.r_[0.,np.cumsum(width*rng.uniform(.91,1.07,divisions))]
        phase=np.interp(np.maximum(t-start,0.),grid,np.arange(len(grid)))
        q=(phase+m[4])%1.
        onset=np.sin(np.pi*.5*np.clip((t-start)/(.73*width),0.,1.))
        height=float(np.clip(.24*m[0],.115,.34))*note.depth
        cycle=pitch-np.linspace(0.,pitch[-1]-pitch[0],41)
        cycle-=cycle.mean()
        shift=height*np.interp(q,GRID,cycle)*onset
        gain=np.clip(np.interp(q,GRID,amp-amp.mean()),-3.,2.)*.35*onset
    else:
        return t,np.zeros_like(t),np.zeros_like(t)
    return t,shift,gain

def align_phase(x,y,pitch):
    # Equal-pitch material. Select the best splice within a single cycle.
    k=int(np.ceil(SR/(440*2**((pitch-69)/12))))
    n=min(700,len(x),len(y)-k)
    if n<80:return 0
    a=np.correlate(y[:n+k],x[:n],mode='valid')
    return int(np.argmax(a))

def stretch(src,at,speed,n):
    pos=at+ramp(n)*speed
    i=np.minimum(pos.astype('i'),len(src)-2)
    return (src[i]+(src[i+1]-src[i])*np.minimum(pos-i,1.)).astype('f')

class PlayingStrings(Strings):
    def __init__(self, name='nylon',seed=7,natural=True,*,tone=None):
        super().__init__(name)
        self.natural=natural
        if natural and name=='nylon':self.bank=tone or nylon()
        if natural:repeat_model()
        preload(self.bank)
        self.mat=material()
        self.rng=np.random.default_rng(601+seed)
        self.repeat_rng=np.random.default_rng(60891+seed)
        self.repeats=0
        self.alternates=0
        self.releases=0
        self.history={}
        self.noise_counts=defaultdict(int)

    def render(self,m,rr=0,prev=None):
        if not isinstance(m,Finger):
            return voice(self.bank,m,rr)
        kind=m.kind
        mag=m.velocity
        s,p=m.string,m.pitch
        if kind in NOISE:
            tag='slap' if kind=='dead' else kind
            j=self.noise_counts[tag]
            self.noise_counts[tag]+=1
            x=self.mat.hit(tag,s,p,0,j)
            if kind=='dead':
                # Stopped strings and only a few cycles of pitch.
                x=x[:round(.080*SR)].copy()
                y=voice(self.bank,replace(m,hold=.05),rr)[:len(x)]
                y*=np.exp(-ramp(len(y))/(SR*.012))
                x[:len(y)]+=y/max(.035,mag)*.52
                return env(x*mag,.022,.042)
            return env(x*mag,min(.25,m.hold),.12)
        if kind in ('natural','artificial'):
            x=self.mat.hit('chime',s,p,9,rr)
            y=x*mag
            if kind=='artificial':
                # Right hand touches a node an octave above a stopped note.
                # The faint fundamental belongs to the actually stopped string.
                base=Pluck(m.time,s,p-12,mag*.12,.16)
                low=voice(self.bank,base,rr)
                q=min(len(y),len(low))
                y[:q]+=low[:q]
            return env(y,min(m.hold,len(y)/SR-.12),.12)
        if kind=='mute':
            level=6+int(mag>.32)+int(mag>.56)
            x=self.mat.hit('mute',s,p,level,rr)
            y=x*mag
            # Retain a trace of the nylon attack and darken the tail rapidly.
            e=voice(self.bank,replace(m,hold=.19),rr)
            q=min(len(y),len(e))
            y[:q]=.83*y[:q]+.28*e[:q]
            y*=np.exp(-ramp(len(y))/(.205*SR))
            return env(y,min(m.hold,.166),.047)
        if kind in ('vibrato','bend'):
            t,b,g=contour(m,self.rng)
            y=voice(self.bank,replace(m,bend=tuple(zip(t,b))),rr)
            y*=10**(.05*np.interp(ramp(len(y))/SR,t,g))
            return y
        if kind in LINK:
            return self.connect(m,rr,prev)
        if kind=='staccato':
            x=voice(self.bank,replace(m,hold=min(m.hold,.22)),rr)
            return env(x,min(m.hold,.178),.031)
        if kind=='snap':
            y=voice(self.bank,m,rr)
            x=self.mat.hit('snap',s,p,3,rr)
            q=min(len(y),len(x))
            y[:q]+=.53*mag*x[:q]*fade_in(q)[::-1]
            return y
        if kind not in ('pick','down','up','roll','tremolo','fan'):
            raise ValueError('unknown articulation '+kind)
        return voice(self.bank,m,rr)

    def connect(self,m,rr,prev):
        """Start at an already vibrating string. Never retrigger the nylon nail."""
        s,p,tag,v=m.string,m.pitch,m.kind,m.velocity
        x,rate,center,norm,_=self.bank.source(m,rr)
        n=round(SR*(m.hold+.13))
        speed=rate/SR*2**((p-center)/12.)
        start=round((.062 if self.natural else .052)*rate)
        if tag=='slide':
            t,semi,g=contour(m,self.rng)
            sec=ramp(n)/SR
            dx=speed*2**(np.interp(sec,t,semi)/12.)
            pos=np.cumsum(dx)
            # Align the take-off with the actual ringing source, not with
            # the phase of an unrelated new attack.
            j=0
            if prev is not None and len(prev)>64:
                chunk=pos[:1600]+start
                test=np.interp(chunk,ramp(int(chunk[-1])+2),x[:int(chunk[-1])+2]).astype('f')
                j=align_phase(prev,test,m.source)
            q=min(len(x),int(pos[-1]+start+pos[j])+2)
            y=np.interp(pos+start+pos[j],ramp(q),x[:q]).astype('f')
            y*=10**(.05*np.interp(sec,t,g))
            y*=.087*v/max(.012,rms(y[:3000]))
            rub=self.mat.hit('rub',s,p,0,rr)
            q=min(len(y),len(rub))
            y[:q]+=rub[:q]*v*(.032 if self.natural else .088)*np.sin(np.pi*ramp(q)/q)
        else:
            source='hammer' if tag=='tap' else tag
            layer=(10 if source=='hammer' else 20)+min(3,abs(p-m.source))
            tip=self.mat.hit(source,s,p,layer,rr)
            sustain=stretch(x,start,speed,n+1200)
            # Real left-hand colour only in the first 75 ms. Match fundamental
            # phase before handing back to the current instrument.
            a,b=round(.022*SR),round(.075*SR)
            j=align_phase(tip[a:b],sustain[a:],p)
            y=sustain[j:j+n]
            y*=.086*v/max(.014,rms(y[:3300]))
            k=fade_in(b-a)
            fraction=(.56 if tag=='hammer' else .64) if self.natural else .87
            weight=np.r_[np.ones(a),1.-k].astype('f')*(fraction if tag!='tap' else .95)
            y[:b]=y[:b]*(1.-weight)+tip[:b]*v*weight
            if tag=='tap':
                snap=self.mat.hit('knock',s,p,0,rr)
                y[:b]+=snap[:b]*(.17*v)*fade_in(b)[::-1]
        if self.natural and prev is not None and len(prev)>240:
            # Legato inherits some of the remaining amplitude. A slide
            # supplies less new energy than a finger striking the fret.
            before=rms(prev[:1024])
            after=rms(y[:1024])
            lift={'hammer':1.42,'pull':1.39,'tap':1.55,'slide':1.10}[tag]
            factor=float(np.clip(lift*before/max(.001,after),.52,1.05))
            y*=.53+.47*factor
            q=min(len(y),round(.096*SR))
            y[:q]*=factor/(.53+.47*factor)+(1.-factor/(.53+.47*factor))*fade_in(q)
        return env(y,m.hold,.112,.0023)

    def release_fingers(self,m,at):
        """Change position without leaving an unreachable bass ringing."""
        if not isinstance(m,Finger):return
        stop=m.kind in ('slap','dead')
        fret=m.pressed
        if not stop and not fret:return
        for s,(start,y) in list(self.voices.items()):
            if s==6 or not stop and s==m.string:continue
            old=self.history.get(s)
            if not stop and (not isinstance(old,Finger) or not old.pressed
                             or abs(fret-old.pressed)<=4):continue
            i=at-start
            if i<0 or i>=len(y):continue
            length=round(SR*(.021 if stop else .048))
            if i+length>=len(y):continue
            # All samples up to contact are unchanged. A lifted fingertip
            # releases faster than an unimpeded natural decay.
            y[i:i+length]*=fade_in(length)[::-1]
            self.voices[s]=start,y[:i+length]
            self.releases+=1

    def add(self,m):
        at=round(m.time*SR)
        if at<self.cursor:raise ValueError('contact in the past')
        self.release_fingers(m,at)
        channel=6 if getattr(m,'kind','') in NOISE else m.string
        prev=self.voices.get(channel)
        tail=None
        if prev:
            start,old=prev
            if at<start:raise ValueError('contact out of order')
            if at<start+len(old):
                tail=old[at-start:]
        rr=self.rr.get(m.pitch,0)
        self.rr[m.pitch]=rr+1
        before=self.history.get(channel)
        if (self.natural and isinstance(m,Finger) and before is not None and
                m.kind in ('pick','down','up','fan','roll','tremolo') and
                m.pitch==before.pitch and 0.<m.time-before.time<1.30):
            accent,tint=target(m,before,self.repeat_rng)
            last=before.pitch+getattr(before,'take',0)
            shift=self.bank.alternate(m,last,tint) if hasattr(self.bank,'alternate') else 0
            self.repeats+=1
            self.alternates+=int(shift!=0)
            m=replace(m,velocity=float(min(.92,m.velocity*10**(accent/20.))),take=shift,tint=tint)
        y=self.render(m,rr,tail)
        if self.natural and channel!=6 and isinstance(m,Finger):colour(y,m,rr)
        if prev:
            if tail is not None:
                length=.009 if getattr(m,'kind','') in LINK else .014
                q=min(len(tail),len(y),round(length*SR))
                cross=fade_in(q)
                if getattr(m,'kind','') in LINK:
                    y[:q]*=cross
                y[:q]+=tail[:q]*(1.-cross)
            if at>self.cursor:
                pre=np.zeros(at-self.cursor,'f')
                i,j=max(self.cursor,start),min(at,start+len(old))
                if i<j:pre[i-self.cursor:j-self.cursor]=old[i-start:j-start]
                y=np.concatenate((pre,y))
                at=self.cursor
        self.voices[channel]=(at,y)
        self.history[channel]=m

def offline(events,instrument='nylon',seed=7,seconds=None,natural=True,*,acoustic=False):
    if acoustic and natural and instrument=='nylon':
        from .body import AcousticStrings
        a=AcousticStrings(seed=seed)
    else:
        a=PlayingStrings(instrument,seed,natural=natural)
    end=max(e.time+e.hold for e in events)+.52 if seconds is None else seconds
    out=[]
    for m in sorted(events,key=lambda e:e.time):
        length=round(m.time*SR)-a.cursor
        if length>0:out.append(a.block(length))
        a.add(m)
    out.append(a.block(round(end*SR)-a.cursor))
    return np.concatenate(out)
