"""One microphone, six strings, fixed response for the entire performance.

This renderer receives only newly written gestures and a monitor level.
The samples belong to a single instrument at all dynamics. Only intentional
pitch gestures move the playhead during a note. No saturation, synthetic
scrapes, chorus or copied input. A locked profile can set a broad response
for the pickup, register, attack and pressure, with no further estimation.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import signal,fft
from .features import change_rate
from .instrument import SR,bank
from .profile import level
from . import material,perspective,dynamics,ringout

@dataclass(frozen=True)
class Guitar:
    family:str='steel'
    pickup:int=1
    brightness:float=.38
    room:float=.289
    pair:int=0
    strength:float=.0
    release:float=1.84
    color:float=.0
    air:float=.128
    tail:float=.318
    hard:float=10.
    response:tuple=()
    gradients:tuple=()
    sustain:object=None

STEEL=Guitar()
NYLON=Guitar('nylon',room=.184)
CLEAN=Guitar('electric',room=.129)
HOUSE=Guitar(hard=1.235,release=1.93,room=.338,tail=.342,air=.162,strength=.064)
HZ=tuple(float(v) for v in 90.*2.**(np.arange(23)/3.))

@lru_cache(24)
def filter_for(guitar):
    # A fixed minimum-phase response is the same at all articulations.
    hz=[0.,49.,80.,105.,138.,195.,255.,360.,475.,640.,940.,1360.,1950.,2600.,
          3350.,4400.,6100.,7800.,9900.,12300.,15500.,18800.,22000.,24000.]
    if guitar.family=='steel':
        curve=[-25,-10,-1.,1.66,1.65,1.72,-.34,-1.27,-1.88,-4.78,-4.3,.86,1.69,.6,
               -.75,.14,1.74,2.11,2.55,1.61,-2.,-6.,-9.,-12.]
    elif guitar.family=='nylon':
        curve=[-23,-12,-1.,1.12,.6,-1.8,-1.1,-1.7,-.45,.51,.73,1.89,2.12,2.54,
               1.83,.58,-1.,-1.53,-1.72,-2.,-4.,-6.,-10.,-12.]
    else:
        curve=[-23,-12,-3.,1.18,.24,-1.86,-1.84,-1.22,.5,.64,1.8,2.01,.47,-1.28,
               -2.95,-5.63,-11.,-17.,-20.,-26.,-32.,-36.,-42.,-48.]
    db=np.array(curve)+guitar.color*np.clip(np.log2(np.maximum(260.,hz)/760.),-1,2.2)
    if guitar.response:
        grid=np.unique(np.r_[hz,HZ])
        db=np.interp(grid,hz,db)+np.interp(np.log2(grid.clip(50.)),np.log2(HZ),guitar.response)
        hz=grid
    lin=signal.firwin2(3073,hz,10.**(db/10),fs=SR)
    return signal.minimum_phase(lin,method='homomorphic').astype('f')

def layer(h,g,guitar):
    if guitar.family=='electric':return guitar.pickup
    if guitar.family=='nylon':return 0
    pressure=h.gain*max(1.,len(g.strings)**.405)
    if h.technique in ('hammer','pull-off','finger','slide'):pressure*=.83
    # A hard stroke can be loud without driving every string to the
    # hardest velocity layer. Preserve the top note through light upbeats.
    if h.s==g.strings[-1][0] and g.multi:pressure*=1.09
    if g.up:pressure*=.93
    if pressure>guitar.hard:return 2
    return 1 if pressure+guitar.strength>.76 else 0

@lru_cache(1)
def kernel_grid():
    return np.log2(fft.rfftfreq(2048,1./SR).clip(55.)),np.log2(HZ)

def impulse(response):
    hz,freq=kernel_grid()
    # A bounded log-magnitude response, no narrow notches or blockwise
    # phase resets. Synthesis starts at the original pluck sample.
    gain=np.interp(hz,freq,response)
    c=fft.irfft(gain*(np.log(10.)/20.))
    c[1:1024]*=2.
    c[1025:]=0.
    ir=fft.irfft(np.exp(fft.rfft(c)))[:858]
    ir[-160:]*=np.linspace(1.,0.,160)**2
    return ir.astype('f')

@lru_cache(192)
def gradient_filters(gradients,p,force):
    register,weight,edge=np.asarray(gradients)
    color=register*np.clip((p-56.)/13.,-1.,1.)+weight*force
    hold=impulse(color-.37*edge)
    return hold,impulse(color+.63*edge)-hold

def voice(y,h,g,guitar):
    pressure=round(float(np.clip((g.gain-1.)/.41,-1.,1.))*8.)/8.
    sustain,contact=gradient_filters(guitar.gradients,h.p,pressure)
    a=signal.oaconvolve(y,sustain)[:len(y)]
    # Separate the force impulse at the source, then let both responses
    # ring out naturally. Linked notes have no new pick impulse.
    if h.technique not in ('hammer','pull-off','slide') and len(y):
        n=min(round(.118*SR),len(y))
        w=np.minimum(1.,np.maximum(0.,(np.arange(n)/SR-.037)/.081))
        edge=y[:n]*(np.cos(w*(np.pi*.5))**2).astype('f')
        z=signal.oaconvolve(edge,contact)[:len(y)]
        a[:len(z)]+=z
    return a

def choose(lib,h,vel):
    # No fallback to a different instrument for muted or connected notes.
    key=lib.closest(h.s,h.p,vel)
    stop=material.boundary(lib,key)
    if stop is None or stop>h.hold+round(.11*SR):return key
    choices=[k for k in lib.info if k[:2]==key[:2] and not material.boundary(lib,k)]
    return min(choices,key=lambda k:abs(k[2]-vel),default=key)

@lru_cache(1)
def basis():
    # Phase-indexed 16-point windowed sinc for genuine bends and glides.
    t=np.arange(-7,9)[None,:]-np.arange(2049)[:,None]/2048
    c=np.sinc(t)*np.sinc(t/8.)
    return (c/c.sum(1,keepdims=True)).astype('f')

def pitch(raw,samples,curve,start,ratio):
    if not curve and ratio==1.:return raw[start:start+samples].copy()
    if curve:
        path=np.asarray(curve,'d')
        semis=np.interp(np.arange(samples)/SR,path[:,0],path[:,1])
        step=ratio*2.**(semis/12.)
        position=start+np.cumsum(step)-step[0]
    else:position=start+np.arange(samples)*ratio
    pos=position[position<len(raw)-1]
    x=np.pad(raw,(7,9))
    frames=np.lib.stride_tricks.sliding_window_view(x,16)
    a=pos.astype('i')
    taps=basis()[np.rint((pos-a)*2048.).astype('i')]
    return np.einsum('ij,ij->i',frames[a],taps)

def release(y,h,guitar,open_string):
    """Damp the vibrating string under the finger. Let the room ring on."""
    muted=h.technique in ('palm-mute','dead')
    next_pluck=bool(h.next_contact and h.next_contact-h.hold<round(.013*SR))
    touch=.009 if next_pluck else (.015 if muted else min(.047,.15*h.hold/SR+.009))
    begin=max(0,min(len(y)-round(.012*SR),h.hold-round(touch*SR*.6)))
    z=y[begin:]
    if not len(z):return
    t=np.arange(len(z),dtype='f')/SR
    w=np.sin(np.minimum(1.,t/(touch*(.95 if next_pluck else 1.41)))*(np.pi*.5))**2
    if next_pluck:
        z*=1.-w
    else:
        tau=(.113 if open_string else .082)*guitar.release*(.58 if muted else 1.)
        # The pickup continues hearing the part of a stopped note which
        # was already in motion. Bass decays later than high strings.
        tail=np.exp(-t/(tau*(1.15-.054*h.s)))
        volume=(.09 if muted else guitar.tail if h.direction is not None else .79*guitar.tail)
        dark=signal.lfilter([.21],[1.,-.79],z).astype('f')
        z[:]=z*(1.-w)+w*volume*tail*(.83*dark+.17*z)
    n=min(len(y),round(.014*SR))
    if n:y[-n:]*=np.linspace(1.,0.,n,dtype='f')**2

def note(h,g,key,lib,guitar,release_plan=None):
    from .strings import TUNING
    raw=material.excitation(lib,key)
    linked=h.technique in ('slide','hammer','pull-off')
    mute=h.technique in ('dead','palm-mute')
    start=round(.025*SR) if linked else 0
    samples=h.hold+round((.32 if not mute else .17)*SR)
    if release_plan is not None:samples=release_plan.length
    if h.next_contact:samples=min(samples,h.next_contact)
    # Keep the natural tuning and transient in every ordinary note.
    ratio=2.**((h.p-key[1])/12.)
    y=pitch(raw,samples,h.motion,start,ratio)
    if not len(y):return y
    n=min(len(y),round((.014 if linked else .00118)*SR))
    y[:n]*=np.sin(np.linspace(0.,np.pi*.5,n,dtype='f'))**2
    if linked:y*=.79
    if mute:
        tau=.039 if h.technique=='dead' else .088
        y*=np.exp(-np.arange(len(y),dtype='f')/(tau*SR))
    if h.technique in ('harmonic','pinch-harmonic'):
        limit=min(.46*SR,440.*2.**((h.p-69)/12)*2.23)
        y=signal.sosfilt(signal.butter(2,limit,fs=SR,output='sos'),y).astype('f')
    if guitar.gradients:y=voice(y,h,g,guitar)
    if release_plan is not None:ringout.apply(y,h,release_plan)
    else:release(y,h,guitar,h.p==TUNING[h.s])
    accent=1.044 if len(g.strings)>1 and h.s==g.strings[-1][0] else 1.
    power=h.gain*(1.11 if h.direction is not None else 1.)
    return y*float(max(1.e-8,power)**1.06*accent)

def damped_strokes(tracks,score,guitar,lib):
    # These contacts are part of the right-hand timeline. Keep their
    # transient on the same strings without using an external noise bed.
    played=0
    for hit in score.ghosts:
        at=round(hit.at*SR)
        if at<0 or at>=tracks.shape[1]:continue
        g=score.gestures[max(0,min(hit.after,len(score.gestures)-1))]
        strings=g.strings[::-1] if hit.up else g.strings
        if not hit.brush:strings=strings[:1]
        for i,(s,p) in enumerate(strings):
            key=lib.closest(s,p,1 if guitar.family=='steel' else guitar.pickup if guitar.family=='electric' else 0)
            raw=material.excitation(lib,key)
            start=at+round(SR*min(.006,hit.size*.31/len(strings))*i)
            length=min(len(raw),round((.022+hit.size)*SR),tracks.shape[1]-start)
            if length<200:continue
            x=raw[:length]
            t=np.arange(length,dtype='f')/SR
            y=signal.sosfilt(signal.butter(2,550.,btype='high',fs=SR,output='sos'),x)
            ring=.25+.38*hit.tone
            y=(.73*y+ring*x)*np.exp(-t/(.014+.011*hit.tone))
            power=np.sqrt(np.mean(y*y))
            y*=min(1.6,.77*hit.strength/(np.sqrt(len(strings))*max(.026,power)))
            y[-144:]*=np.linspace(1.,0.,144)
            tracks[s,start:start+length]+=y.astype('f')
        played+=1
    return played

def monitor(tracks,guitar,sr,channels,target):
    a=tracks.sum(0)
    y=signal.oaconvolve(a,filter_for(guitar))[:len(a)].astype('f')
    from .acoustics import room_filter
    def room(side):
        ir=perspective.rooms()[guitar.pair,side]
        reflected=signal.oaconvolve(y,ir)[:len(y)]
        ambient=signal.oaconvolve(y,room_filter('steel',side))[:len(y)]
        return y+reflected*guitar.room+ambient*guitar.air
    if channels==2:
        left=room(0)
        right=room(1)
        y=np.column_stack((left,right))
    else:y=room(0)
    x=change_rate(y,SR,sr)
    n=min(len(x),round(.079*sr))
    if n:x[-n:]*=np.linspace(1.,0.,n,dtype='f').reshape((-1,)+(1,)*(x.ndim-1))
    # One gain for the whole performance. No sample-by-sample clipping.
    scale=min(target/max(1.e-7,level(x,sr)),.831/max(.0001,float(np.max(abs(x)))))
    return (x*scale).astype('f')

def render(score,guitar,monitor_level,sr=SR,channels=1,check=None,*,stage=0,publish=None,connected=False):
    from .acoustics import instructions
    from .strings import TUNING
    rng=np.random.default_rng([int(score.seed),score.intent.turn,34452])
    actions=score.gestures
    strikes=sorted(instructions(score,guitar,rng),key=lambda h:h.sample)
    if connected and guitar.sustain:
        raise ValueError('请选择一种延音处理方式。')
    releases=ringout.schedule(score,strikes) if connected else [None]*len(strikes)
    energy=None
    if guitar.sustain and guitar.sustain.learned:
        from .string_hold import evaluate
        energy=evaluate(actions,strikes)
    tail=.58 if not guitar.sustain else 2.14*guitar.sustain.finish+.32
    length=max(h.sample+h.hold for h in strikes)+round(tail*SR)
    if connected:length=ringout.capacity(length,strikes,releases)
    tracks=np.zeros((6,length),'f')
    target=float(np.clip(monitor_level,.0006,dynamics.HEADROOM))*(.46 if score.backing else .916)
    detail=[dict(route='resident',action=g.articulation,strings=[]) for g in actions]
    lib=bank(guitar.family)
    issued=False
    for i,h in enumerate(strikes):
        if check:check()
        if stage and publish and not issued and h.index>=stage:
            issued=True
            if all(v.index<stage for v in strikes[:i]) and all(v.index>=stage for v in strikes[i:]):
                stop=actions[stage].t
                until=max([stop]+[g.t+max(g.duration,*g.string_hold) if g.string_hold
                                  else g.t+g.duration for g in actions[:stage]])
                preview=tracks[:,:round((until+.58)*SR)].copy()
                damped_strokes(preview,score,guitar,lib)
                x=monitor(preview,guitar,sr,channels,target)
                if check:check()
                publish(x,detail[:stage],stop)
        g=actions[h.index]
        vel=layer(h,g,guitar)
        key=choose(lib,h,vel)
        if guitar.sustain:
            from .sustain import play
            y=play(h,g,key,lib,guitar,score,energy[i] if energy is not None else None)
        else:y=note(h,g,key,lib,guitar,releases[i])
        n=min(len(y),length-h.sample)
        if n>0:tracks[h.s,h.sample:h.sample+n]+=y[:n]
        detail[h.index]['strings'].append(dict(string=6-h.s,pitch=h.p,lib=lib.name,key=list(key),
             source_rate=SR,contact_sample=h.sample,contact=round(h.sample/SR,5),hold=round(h.hold/SR,5),
             length=round(n/SR,5),relative_gain=round(h.gain,4)))
        if releases[i]:detail[h.index]['strings'][-1]['release']=releases[i].kind
    if check:check()
    detail[0]['soft_strokes']=damped_strokes(tracks,score,guitar,lib)
    return monitor(tracks,guitar,sr,channels,target),detail
