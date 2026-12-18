"""Independent strings, measured excitations, damping and body/amp response.

The engine accepts events and an estimated profile. No audio from the call can
be addressed by the renderer, including during emergency/low-latency paths.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy import fft,signal,ndimage
from .features import change_rate
from .profile import CENTERS,averaged,level
from .instrument import SR,bank
from .strings import TUNING
from .imprint import retone,contour,min_phase
from . import circuit,contact,shaping,pedals,tint,dynamics,ghost,pressure,diffuse,sympathy,material,perspective,ringout

@dataclass(frozen=True)
class Strike:
    index:int
    s:int
    p:int
    sample:int
    hold:int
    gain:float
    layer:int
    motion:tuple
    technique:str
    direction:bool|None
    color:tuple=()
    next_contact:int=0
    fret_lift:tuple=()

def instructions(score,profile,rng):
    # Right hand traverses strings, left hand stops a previous note on
    # that string, but a neighbouring open string can continue ringing.
    lifts={}
    for i,g in reversed(list(enumerate(score.gestures))):
        previous=dict(g.pitch_paths)
        if g.up:order=range(len(g.strings)-1,-1,-1)
        else:order=range(len(g.strings))
        n=len(g.notes)
        jitter=rng.uniform(.74,1.27,max(n-1,0))
        stagger=np.r_[0.,np.cumsum(jitter)/max(.000001,jitter.sum())]*g.spread
        for k,j in enumerate(order):
            s,p=g.strings[j]
            start=g.t+(float(g.offsets[j]) if g.offsets else float(stagger[k]))
            amplitude=g.gain*(g.dynamics[j] if g.dynamics else 1.)
            at=round(start*SR)
            end=round((g.t+(g.string_hold[j] if g.string_hold else g.duration))*SR)
            hold=max(round(.046*SR),end-at)
            if not g.dynamics:
                if not g.up and j==0 and n>=3:amplitude*=1.08
                if j==n-1 and n>2:amplitude*=1.06
            next_contact=max(1,lifts[s]-at) if s in lifts else 0
            if next_contact:hold=min(hold,next_contact)
            lifts[s]=at
            gain=amplitude/max(1.,n**.50)
            if n>=3:gain*=1.13
            if profile.family=='electric':
                layer=profile.pickup
            else:
                color=amplitude+.40*(profile.brightness-.43)+rng.normal(0.,.065)
                if g.articulation=='finger':color-=.15
                layer=0 if color<.79 else (1 if color<1.09 else 2)
            if g.contacts and n==1:
                for m,(delay,pitch,action,accent) in enumerate(g.contacts):
                    offset=round(delay*SR)
                    if hold-offset<.038*SR:break
                    end=round(g.contacts[m+1][0]*SR) if m+1<len(g.contacts) else hold
                    sustain=min(end,hold)-offset
                    if action=='tremolo':sustain-=round(.007*SR)
                    yield Strike(i,s,pitch,at+offset,max(round(.032*SR),sustain),gain*accent,layer,(),action,None,
                                 next_contact=max(1,end-offset))
            else:
                yield Strike(i,s,p,at,hold,gain,layer,previous.get(s,()),g.articulation,g.up,
                             dict(g.color_paths).get(s,()),next_contact,g.fret_lift)

def source(shot,profile):
    name=profile.family
    lib=bank(name)
    if name=='nylon':
        from . import nylon
        if nylon.finger(shot):return lib,nylon.source(lib,shot.s,shot.p)
    layer=shot.layer
    key=lib.closest(shot.s,shot.p,layer)
    if name=='electric' and shot.technique in ('palm-mute','harmonic','pinch-harmonic'):
        other=bank('articulations')
        mode={'palm-mute':0,'harmonic':1,'pinch-harmonic':2}[shot.technique]
        if (shot.s,shot.p,mode) in other.info:return other,(shot.s,shot.p,mode)
        same=[k for k in other.info if k[1]==shot.p and k[2]==mode]
        if same and shot.technique=='harmonic':return other,min(same,key=lambda k:abs(shot.s-k[0]))
    return lib,key

_LOWER=signal.butter(1,1220.,fs=SR,output='sos')
_HIGH=signal.butter(1,62.,'highpass',fs=SR,output='sos')
_PICK_EDGE=signal.butter(2,1790.,'highpass',fs=SR,output='sos')

def pick_edge(y,pick,profile):
    """Use a real alternate tremolo attack without switching the ringing DI."""
    lib,key=pick
    size=min(len(y),round(.038*SR))
    if size<96:return
    other=material.excitation(lib,key)[:size]
    if len(other)<size:return
    edge=contact.standardize(other,lib,key,profile)
    # Zero phase, aligned to the same pluck. Match the local energy of the
    # pick, not the fundamental. Fade before the next right-hand contact.
    a,b=signal.sosfiltfilt(_PICK_EDGE,np.stack((y[:size],edge)),axis=-1)
    level=np.clip(np.linalg.norm(a)/max(1.e-6,np.linalg.norm(b)),.35,1.65)
    fade=np.cos(np.linspace(0.,np.pi/2,size))**2
    y[:size]+=.78*fade*(level*b-a)

def pluck(shot,lib,key,profile,repeated,rng,estimated=None,gesture=None,release_plan=None,pick=None):
    row=lib.info[key]
    if lib.name=='nylon' and key[2]==0:
        from . import nylon
        raw=nylon.free_string(lib,key)
    else:raw=contact.vibration(shot,lib,key,material.excitation(lib,key))
    technique=shot.technique
    finger=technique=='finger'
    mute=technique in ('palm-mute','dead')
    legato=technique in ('slide','hammer','pull-off')
    release=.031 if mute else .036 if legato else .109 if finger else .066
    release=min(release,.28*shot.hold/SR)
    stopped=profile.damping.touches>0 and not legato and not mute and shot.hold<.72*SR
    # Rearticulation arrests the old vibration at string contact. A
    # separate finger-stop envelope before it creates an audible hole.
    if shot.next_contact and shot.next_contact-shot.hold<round(.009*SR):stopped=False
    if stopped:release=min(.46,max(.25 if shot.direction is not None else .148,2.57*profile.damping.decay))
    if shot.fret_lift:
        release=float(np.clip(shot.fret_lift[1]-shot.hold/SR+.066,.082,.498))
    target=shot.hold+round(release*SR)
    if shot.next_contact:target=min(target,shot.next_contact+round(.010*SR))
    if release_plan is not None:target=release_plan.length
    # Local intonation offset comes from the measured string. Small tuning and
    # continuous expression are the only resampling on the normal path.
    cents=profile.cents-row['cents']*.87+rng.normal(0.,1.54 if repeated else 1.13)
    steps=shot.p-key[1]+.01*cents
    transient=max(0,row['main_peak']-row['onset']-476)
    start=min(520,transient)
    actual_legato=lib.name=='touch' and key[2]>=10
    if legato and not actual_legato:start+=round(.019*SR)
    if shot.motion:
        path=np.asarray(shot.motion)
        positions=np.arange(target,dtype='f')
        pitch=np.interp(positions,path[:,0]*SR,path[:,1])
        phase=np.cumsum(2.**((pitch+steps)/12))
    else:
        # The initial transverse pull raises tension. Let it settle, with
        # a fresh pressure and decay on each right-hand excitation.
        t=np.arange(target,dtype='d')/SR
        press=(rng.uniform(-.008,.049)+.012*shot.gain)*np.exp(-t/rng.uniform(.017,.081))
        press+=rng.uniform(.004,.019)*np.sin(t*rng.uniform(8.,18.)+rng.uniform(0.,6.))
        if gesture is not None:
            times,control=gesture
            press+=np.interp(t,times,control[:,0])
        phase=np.cumsum(2.**((steps+press)/12))-1.
        phase[0]=0.
    # Gentle attack variation models the changing point of contact. Do not
    # restart a delayed duplicate pluck or impose a periodic oscillator.
    phase+=start
    n=min(target,int(np.searchsorted(phase,len(raw)-2)))
    phase=phase[:n]
    a=phase.astype(np.int32)
    frac=(phase-a).astype('f')
    y=raw[a]*(1.-frac)+raw[a+1]*frac
    if not n:return y
    if pick is not None:pick_edge(y,pick,profile)
    onset=.0028 if actual_legato else .012 if legato else rng.uniform(.0014,.0045)
    initial=min(n,round(onset*SR))
    y[:initial]*=np.linspace(0.,1.,initial,dtype='f')**.8
    if lib.name not in ('articulations','soundboard') and technique=='harmonic':
        # Dampen off-node partials and let the clear harmonic bloom.
        cutoff=min(.44*SR,440*2**((shot.p-69)/12)*2.6)
        y=signal.sosfilt(signal.butter(2,cutoff,fs=SR,output='sos'),y).astype('f')
    y=contact.standardize(y,lib,key,profile)
    agree=profile.selection in ('auto','locked',profile.family)
    if estimated is not None:
        y=tint.tint(y,SR,shot,estimated,profile)
    elif agree and shot.direction is None and not mute and not shot.motion and technique!='double' and profile.drive<.58:
        y=retone(y,shot.p,profile.imprint,SR,legato)
    if agree and not mute:
        y=contour(y,SR,profile.imprint,shot.direction is not None,legato,rng)
    if legato:y*=.89
    if mute:
        # Damping starts at contact. Where a measured stop is available it
        # already includes the palm and bridge sound.
        length=.092 if lib.name not in ('articulations','touch','touch_bridge','soundboard') else .338
        y*=np.exp(-np.arange(n,dtype='f')/(SR*length))
    else:
        y*=np.linspace(1.,.9 if finger else .966,n,dtype='f')
    y=contact.color(shot,y,profile,rng)
    if shot.color or gesture is not None:
        # In real bends the upper partials and the pressure evolve together.
        # Control-rate dB motion rides on the actual string's natural envelope.
        if shot.color:t,db,tilt=np.asarray(shot.color,dtype='f').T
        else:
            t,control=gesture
            db,tilt=control[:,1:].T
        samples=np.arange(len(y),dtype='f')
        delta=np.interp(samples,t*SR,tilt).astype('f')
        base=np.interp(samples,t*SR,db).astype('f')
        lower=signal.sosfilt(_LOWER,y).astype('f')
        y+=(y-lower)*np.expm1(delta*np.float32(np.log(10.)/20.))
        y*=np.exp(base*np.float32(np.log(10.)/20.))
    # Equal-power entry to a damped string release. No hard stop at note-off.
    if release_plan is not None:
        ringout.apply(y,shot,release_plan)
    elif shot.fret_lift and n>=shot.hold:
        opened=shot.p==TUNING[shot.s]
        db=float(shot.fret_lift[0])*(.57 if opened else .73)
        scale=10.**(-.05*db)
        a=max(0,shot.hold-round(.015*SR))
        t=(np.arange(a,n,dtype='f')-shot.hold)/SR
        pressure=np.clip((t+.015)/.036,0.,1.)
        gate=pressure*pressure*(3.-2.*pressure)
        tail=scale*np.exp(-np.maximum(t,.0)/(.61 if opened else .44))
        sound=y[a:]
        rounded=signal.lfilter([.31],[1.,-.69],sound).astype('f')
        sound*=1.-gate+gate*tail*.38
        sound+=rounded*(.62*gate)*tail
    elif stopped and n>=shot.hold:
        stop=profile.damping
        size=min(round((.010+.92*stop.release)*SR),round(.33*shot.hold))
        a=max(0,shot.hold-size)
        t=np.arange(a,n,dtype='f')-a
        width=max(2.,size*1.18)
        # stop.tail is relative to the attack, not to the already attenuated
        # string. A staccato sample can have a 20 dB fall of its own.
        # A second full mute here produced near-silence after every stop.
        count=min(max(1,n-shot.hold),round(.062*SR))
        early=y[:min(shot.hold,round(SR*.102))]
        tail=y[shot.hold:shot.hold+count]
        initial=np.sqrt(np.mean(early*early)+1.e-9)
        natural=np.sqrt(np.mean(tail*tail)+1.e-9) if len(tail) else initial
        simultaneous=shot.direction is not None
        bloom=stop.tail*((1.25 if simultaneous else 1.03)+.25*profile.imprint.stop)
        bloom=min(1.,bloom*initial/max(.015,natural))
        gate=np.cos(np.minimum(1.,t/width)*np.pi*.5)**2
        # A fretting finger shortens the speaking length. Contact damps
        # high partials faster; open neighbours outlive the stopped string.
        opened=shot.p==TUNING[shot.s]
        decay=stop.decay*(1.11 if opened else .91)
        if stop.late_count and stop.tail>.002:
            measured=np.clip(.145/max(.32,np.log(1.12*stop.tail/stop.late)),.036,.26)
            trust=min(.84,.41+.14*stop.late_count)
            decay=(1.-trust)*decay+trust*measured
        if simultaneous:decay*=1.19
        else:decay*=.82
        ring=bloom*np.exp(-np.maximum(.0,t-size)/(decay*SR))
        e=y[a:]
        if len(e)>192:
            damped=signal.lfilter([.22],[1.,-.78],e).astype('f')
            e*=gate+ring*(1.-gate)*.47
            e+=damped*(.53*ring)*(1.-gate)
        else:e*=gate+ring*(1.-gate)
    elif n>shot.hold:
        r=n-shot.hold
        y[-r:]*=np.cos(np.linspace(.0,np.pi*.5,r,dtype='f'))**2
    if release_plan is None:
        tail=min(n,max(80,round(SR*(.010 if shot.next_contact and n-shot.hold<.018*SR else .017 if mute else .028))))
        y[-tail:]*=np.linspace(1,0,tail,dtype='f')
    if n>75:
        attack=min(n,round(SR*rng.uniform(.031,.072)))
        sharp=(1.04 if shot.direction is False else .985)+rng.normal(0.,.065)
        y[:attack]*=np.linspace(sharp,1.,attack,dtype='f')
    return y*float(shot.gain)

@lru_cache(6)
def body_filter(kind):
    # Early reflections and sympathetic modes only. Most of the instrument
    # response is already present in the real single-string recording.
    electric=kind=='electric'
    length=round((.19 if electric else .36)*SR)
    t=np.arange(length,dtype='f')/SR
    rng=np.random.default_rng(177+(0 if electric else 1))
    y=np.zeros_like(t)
    for s,p in enumerate(TUNING):
        f=440*2**((p-69)/12)
        for k in (1,2,3):
            y+=(1./k)*np.sin(t*2*np.pi*f*k)*np.exp(-t*(18.+k*5.))
    y*=.014/max(1.e-9,np.linalg.norm(y))
    if electric:y*=.38
    y[:24]=0.
    y[0]=1.
    return y

@lru_cache(8)
def room_filter(kind,right):
    n=round((.51 if kind=='nylon' else .65)*SR)
    rng=np.random.default_rng(15533+int(right))
    impulse=rng.normal(size=n).astype('f')
    impulse=signal.sosfilt(signal.butter(2,(135,6100),btype='bandpass',fs=SR,output='sos'),impulse).astype('f')
    impulse*=np.exp(-np.arange(n,dtype='f')*(6.9/n))
    impulse[:670]=0.
    impulse/=max(.001,float(np.linalg.norm(impulse)))
    for time,level in ((.0067,.39),(.0124,-.38),(.0231,.34),(.0337,.27),(.0482,-.26)):
        impulse[round(time*SR)+int(right)*37]+=level
    return impulse

def cabinet(y,profile):
    if profile.family!='electric':return y
    hp=signal.sosfilt(_HIGH,y).astype('f')
    gain=profile.drive
    if gain<.19 and profile.amp:
        key='cabinet_clean' if profile.amp==1 else 'cabinet_vintage'
        hp=circuit.process(hp*.71,circuit.load(key))/.71
    if gain>.04 and profile.pedal>=0:
        # The model was measured at a single hardware setting. Vary the
        # preamplifier level and parallel clean path, not a fictional knob.
        arm=profile.pedal
        scale=float(np.clip(.058+.246*gain,.061,.309))
        y=pedals.effect(hp*scale,arm,pedals.load())
        parallel=float(np.clip((gain-.031)*1.38,.0,.982))
        reference=(.32,.48,.55)[arm]
        hp=hp*(1.-parallel)+y*(parallel/reference)
    # Band-limited clean amplifier path always preserves the original attack.
    cutoff=min(10500.,5050.+2800*profile.brightness)
    tone=signal.butter(2,cutoff,fs=SR,output='sos')
    return signal.sosfilt(tone,hp).astype('f')

def match_filter(source,target,amount,correction=(),mix=0.):
    # Short minimum-phase equalizer from a smoothed, level-free, broad-band
    # difference. Do not transplant individual spectral lines of the call.
    diff=ndimage.gaussian_filter1d(np.asarray(target)-source,1.12)
    diff-=np.mean(diff[3:19])
    if correction and mix>0.:
        diff=diff*(1.-mix)+np.asarray(correction)*mix
    delta=np.clip(diff,-16.,11.)
    delta[:5]*=np.linspace(.07,.73,5)
    delta[-4:]*=np.linspace(1.,.45,4)
    return min_phase(np.r_[0.,CENTERS],np.r_[0.,delta*amount],SR,n=2048,support=768)

def render(score,profile,sr,channels=1,check=None,*,stage=0,publish=None,inspect_dry=None,connected=False,match_tone=False,
           steady=True,colour=True):
    rng=np.random.default_rng([int(score.seed),score.intent.turn,34452])
    notes=score.gestures
    end=max(g.t+max((g.duration,*g.string_hold)) for g in notes)
    if score.ghosts:end=max(end,max(hit.at+hit.size for hit in score.ghosts))
    pad=max(.29,min(1.84,profile.delay*3.3),profile.room*3.1,min(.78,.27+.91*profile.space.wet),
            min(.532,3.11*profile.damping.decay+.035) if profile.damping.touches else .0)
    length=round((end+pad)*SR)
    log=[dict(route='performed',action=g.articulation,strings=[]) for g in notes]
    last={}
    requests=sorted(instructions(score,profile,rng),key=lambda o:o.sample)
    releases=ringout.schedule(score,requests) if connected else [None]*len(requests)
    if connected:length=ringout.capacity(length,requests,releases)
    tracks=np.zeros((6,length),dtype='f')
    learned=tint.guide(profile.identity,requests,profile)
    control=pressure.shape(requests,profile,score.seed+score.intent.turn*71)
    issued=False
    for j,h in enumerate(requests):
        if check:check()
        if stage and h.index>=stage and not issued:
            # A leading view reads the exact same dry plucks. Its effects
            # and residuals use their own copy of state and never advance
            # the sequence which will be heard after the crossover.
            import copy
            from .stream import first_part
            issued=True
            if all(v.index<stage for v in requests[:j]) and all(v.index>=stage for v in requests[j:]):
                stop=notes[stage].t
                lead=first_part(score,stage)
                keep=max(stop,max(g.t+g.duration for g in lead.gestures))
                n=min(length,round((keep+pad)*SR))
                preview,detail=mix(lead,profile,sr,channels,check,copy.deepcopy(rng),
                            tracks[:,:n].copy(),copy.deepcopy(log[:stage]),match_tone,colour)
                if check:check()
                publish(preview,detail,stop)
        lib,key=source(h,profile)
        pick=None
        prior=last.get(h.s)
        # Repeated finger contacts retain their material. The flagged
        # high positions have separate body-mode removal in free_string.
        if lib.name!='nylon' or key[2]!=0:
            proposed=contact.alternate(h,lib,key,profile,prior,rng)
            lib,key=contact.same_pickup(h,(lib,key),proposed,profile) if steady else proposed
            lib,key=material.safe(h,lib,key,profile)
            if h.technique=='tremolo' and steady and lib.name=='electric' and proposed[0].name.startswith('touch'):
                limit=material.boundary(*proposed)
                if min(proposed[0].info[proposed[1]]['samples'],limit if limit is not None else SR)>=.045*SR:
                    pick=proposed
        attack,contact_key=pick or (lib,key)
        repeated=prior==(attack.name,contact_key,h.p)
        last[h.s]=(attack.name,contact_key,h.p)
        touch=control.get(j)
        y=pluck(h,lib,key,profile,repeated,rng,learned.get((h.s,h.p,h.gain)),touch,releases[j],pick)
        n=min(len(y),length-h.sample)
        if n>0:tracks[h.s,h.sample:h.sample+n]+=y[:n]
        log[h.index]['strings'].append(dict(string=6-h.s,pitch=h.p,lib=attack.name,
                      contact_sample=h.sample,relative_gain=round(h.gain,4),source_rate=SR,
                      key=list(contact_key),contact=round(h.sample/SR,5),hold=round(h.hold/SR,5),
                      length=round(n/SR,5),same_key=repeated,
                      pitch_motion_cents=round(float(touch[1][:,0].std()*100),2) if touch is not None else None))
        if pick is not None:
            log[h.index]['strings'][-1].update(sustain_lib=lib.name,sustain_key=list(key))
        if releases[j]:log[h.index]['strings'][-1]['release']=releases[j].kind
    if inspect_dry:inspect_dry(tracks,requests)
    return mix(score,profile,sr,channels,check,rng,tracks,log,match_tone,colour)

def mix(score,profile,sr,channels,check,rng,tracks,log,match_tone=False,colour=True):
    length=tracks.shape[1]
    notes=score.gestures
    from . import airwood
    generated=airwood.play(tracks,score,profile,log,rng,natural=colour) if airwood.enabled(score,profile) else None
    if check:check()
    if generated is not None:
        y=generated
        eq=match_filter(averaged(y,SR),profile.curve,.21)
        y=signal.oaconvolve(y,eq)[:length].astype('f',copy=False)
        follow=True
    else:
        if profile.family=='steel' and score.search.get('left_hand'):
            from . import wood
            tracks=wood.apply(tracks,score,profile,log)
            if check:check()
        log[0]['contacts']=contact.friction(tracks,score,profile,rng)
        log[0]['soft_strokes']=ghost.play(tracks,score,profile,rng)
        y=tracks.sum(0)
        if profile.family=='nylon' and profile.board.index>=0:
            from . import bridge
            y=bridge.render(y,notes,profile.board,score.seed+score.intent.turn*73)
        else:y=signal.oaconvolve(y,body_filter(profile.family))[:length]
        y=cabinet(y,profile)
        if check:check()
        follow=profile.selection in ('auto','locked',profile.family)
        mix=.43 if not profile.imprint.notes else .165
        if profile.drive>.22:mix=.0
        eq=match_filter(averaged(y,SR),profile.curve,.89 if follow else .41,
                        profile.correction,mix if follow else 0.)
        y=signal.oaconvolve(y,eq)[:length].astype('f',copy=False)
        y=shaping.play(y,SR,notes,profile)
        y=dynamics.balance(y,SR,notes,profile)
        y=diffuse.perform(y,notes,profile,score.seed+score.intent.turn*113)
    y,log[0]['releases']=sympathy.render(y,score,profile,score.seed+score.intent.turn*113)
    if check:check()
    if profile.chorus>.015:
        at=np.arange(len(y),dtype='d')
        delay=SR*(.015+.0037*np.sin((.63*2*np.pi/SR)*at)+.00078*np.sin((1.31*2*np.pi/SR)*at))
        y+=np.interp(at-delay,at,y,left=0.)*profile.chorus
    if profile.echo>.02 and profile.delay>.01:
        for n in range(1,5):
            shift=round(n*profile.delay*SR)
            if shift>=len(y):break
            y[shift:]+=y[:-shift]*float(profile.echo*(.32**(n-1)))
    wet=profile.room
    if channels==2:
        side=np.sum(tracks*np.linspace(-.08,.08,6,dtype='f')[:,None],0)
        side=signal.oaconvolve(side,eq)[:length]
        channels_out=[]
        for i in range(2):
            room=signal.oaconvolve(y,room_filter(profile.family,i))[:length]
            channels_out.append(perspective.mix(y,profile.space,i)+wet*room+side*(-1 if i else 1))
        y=np.stack(channels_out,axis=1)
    else:
        direct=y
        y=perspective.mix(direct,profile.space)
        if wet>.001:y=y+wet*signal.oaconvolve(direct,room_filter(profile.family,False))[:length]
    from . import finish,resound,ambience
    y=finish.adjust(y,SR,profile)
    if check:check()
    if generated is None:y=resound.perform(y,SR,notes,profile)
    if check:check()
    if generated is None or profile.space.phone>.5:
        y,log[0]['ambience']=ambience.perform(y,SR,notes,profile)
    if generated is None and follow and profile.family=='steel' and profile.ringdown.table and len(notes)>=4:
        from . import decay,voiced
        if check:check()
        y=decay.render(y,SR,voiced.events(notes),profile.ringdown,level=1.10,color=.0)
        log[0]['ringdown']=profile.ringdown.count
    if match_tone and follow:
        from . import toneprint
        if check:check()
        y,log[0]['tone_match']=toneprint.apply(y,SR,notes,profile)
    if colour and follow:
        from . import colour_motion
        if check:check()
        y,log[0]['colour_motion']=colour_motion.apply(y,notes,profile,generated is not None)
    y=change_rate(y,SR,sr)
    if profile.learned and notes:
        from . import earmatch
        fit=earmatch.condition(profile.learned,np.median([max(g.notes) for g in notes]),
                              sum(g.multi for g in notes)/len(notes))
        y=earmatch.apply(y,sr,[g.t for g in notes],fit,log[0])
    if log[0].get('body_transfer') and profile.intensity.loudness:
        from . import contrast
        controls={}
        y=contrast.apply(y,sr,profile.intensity,.83,.34,controls)
        log[0]['contrast']=controls
    rms=max(1.e-7,level(y,sr))
    target=np.clip(profile.level,.0006,dynamics.HEADROOM)*(.47 if score.backing else .94)
    from . import shade
    trim=shade.monitor(y,sr,notes,rms,profile.shading)
    target*=trim
    log[0]['phrase_level_db']=round(float(20.*np.log10(trim)),3)
    y*=float(target/rms)
    # Smooth limiting only on peaks, with headroom for output device gain.
    a=abs(y)
    mask=a>.74
    if mask.any():y[mask]=np.sign(y[mask])*(.74+.193*np.tanh((a[mask]-.74)/.193))
    fade=min(len(y),round(.064*sr))
    y[-fade:]*=np.linspace(1,0,fade,dtype='f').reshape((-1,)+(1,)*(y.ndim-1))
    return y.astype('f',copy=False),log
