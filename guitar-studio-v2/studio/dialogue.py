"""Musical memory and turn intent. No saved audio, no global cross-player state."""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import Counter
import math
import numpy as np
from .timefeel import Feel,feel_from
from .tonal import Key,local_key,split_phrases

@dataclass(frozen=True)
class Idea:
    contour:tuple
    rhythm:tuple
    attack:tuple
    origin:int
    anchor:int
    def describe(self):
        return dict(intervals=self.contour,rhythm=[round(x,3) for x in self.rhythm],from_turn=self.origin)

def sketch(seq,feel,turn):
    """Prefer cells that recur elsewhere and retain accents across rests."""
    melodic=[g for g in seq if len(g.notes)<=2]
    if len(melodic)>=4:seq=melodic
    intervals=np.diff([max(g.notes) for g in seq])
    durations=np.diff([g.t for g in seq])/feel.local
    length=max(0,min(len(intervals),4 if len(seq)>=10 else 3))
    if not length:
        return Idea((),(),(float(seq[0].gain),),turn,max(seq[0].notes))
    cells=[tuple(map(int,intervals[i:i+length])) for i in range(len(seq)-length)]
    fragments=Counter(tuple(np.sign(v[:2])) for v in cells)
    def merit(i):
        cell=cells[i]
        return (1.36*math.log(fragments[tuple(np.sign(cell[:2]))])+.32*len(set(cell))
               +.64*float(seq[i].gain)-.087*max(map(abs,cell))+.23*(i==0)
               +.25*(i==len(cells)-1)-.32*max(0.,max(durations[i:i+length])-1.5)
               -1.15*(max(map(abs,cell))==0))
    start=max(range(len(cells)),key=merit)
    return Idea(cells[start],tuple(map(float,durations[start:start+length])),
                tuple(g.gain for g in seq[start:start+length+1]),turn,max(seq[start].notes))

@dataclass(frozen=True)
class Turn:
    user:tuple
    response:tuple
    idea:Idea
    key:Key
    feel:Feel
    profile:object
    role:str
    complete:bool
    support:bool

@dataclass(frozen=True)
class Context:
    turns:tuple=()
    count:int=0
    themes:tuple=()
    @property
    def last(self):
        return self.turns[-1] if self.turns else None
    def commit(self,events,score,profile,played=None,complete=None):
        # A speculative plan or cancelled unplayed response never becomes context.
        n=len(score.gestures)
        if played is None:played=n
        if played<=0:return self
        data=score.intent
        def light(g):return replace(g,pitch_paths=(),dynamics=(),color_paths=(),contacts=())
        call=tuple(light(g) for g in events[-24:])
        reply=tuple(light(g) for g in score.gestures[:played][-24:])
        t=Turn(call,reply,data.idea,data.key,data.feel,profile,data.role,
               played==n if complete is None else bool(complete),data.support)
        keep=self.themes
        if data.idea.contour and len(keep)<1+int(self.count/3) and any(data.idea.contour):
            keep=(*keep,data.idea)[-10:]
        return Context((*self.turns,t)[-48:],self.count+1,keep)

@dataclass(frozen=True)
class Intent:
    key:Key
    feel:Feel
    idea:Idea
    theme:Idea
    turn:int
    role:str
    support:bool
    strummed:bool
    intensity:float
    pressure:float
    register:float
    span:float
    ringing:float
    pulse:float
    continuity:float
    starts:tuple
    harmonic_run:tuple
    changed:bool
    pedal:int|None=None
    detached:float=0.
    chord_width:float=0.
    cycle:object=None
    entrance:object=None
    def describe(self):
        return dict(key=self.key.describe(),pulse=self.feel.describe(),motif=self.idea.describe(),
            theme=self.theme.describe(),turn=self.turn,role=self.role,accompany=self.support,
            chordal_call=self.strummed,energy=round(self.intensity,3),tension=round(self.pressure,3),
            continuity=round(self.continuity,3),change=self.changed,phrase_starts=self.starts,
            pedal=self.pedal,detached=round(self.detached,3),chord_width=round(self.chord_width,2),
            coordination=self.cycle.public() if self.cycle else None,
            harmonic_path=[dict(t=round(g.t,3),name=g.label) for g in self.harmonic_run])

def accents(events):
    """Collapse strum repetitions for harmony only; keep all their rhythm in the call."""
    seen=[]
    for g in events:
        if g.root<0 or len(g.strings)<3:continue
        if not seen or g.root!=seen[-1].root or g.quality!=seen[-1].quality:seen.append(g)
    return tuple(seen)

def affinity(a,b):
    if not a.contour or not b.contour:return .0
    n=min(len(a.contour),len(b.contour))
    d=np.abs(np.asarray(a.contour[:n])-np.asarray(b.contour[:n]))
    r=np.abs(np.log(np.maximum(.05,a.rhythm[:n])/np.maximum(.05,b.rhythm[:n])))
    return float(.59*np.exp(-d*.54).mean()+.41*np.exp(-r*1.89).mean())

def understand(events,profile,context,mode,seed,support=False,*,acoustic=None):
    last=context.last
    fresh=local_key(events)
    feel=feel_from(events,acoustic=acoustic)
    changed=False
    if last:
        # Strong new evidence is allowed to change meter or tonal centre immediately.
        fold=abs(math.log2(feel.local/last.feel.local))
        tempo_break=abs(fold-round(fold))>.225 and feel.reliable>=.47
        tonal_break=(fresh.tonic!=last.key.tonic and
                     (fresh.confidence>.51 or sum(fresh.profile[i] for i in range(12) if last.key.weights[i]<.46)>.26))
        changed=tempo_break or tonal_break
        if not changed:
            fresh=local_key(events,last.key)
            feel=feel_from(events,last.feel,acoustic)
    idea=sketch(events,feel,context.count+1)
    connection=affinity(idea,last.idea) if last else 0.
    chord_fraction=sum(len(g.notes)>=3 for g in events)/len(events)
    strummed=chord_fraction>=.48
    dynamics=np.array([g.gain for g in events])
    movement=np.array([max(g.notes) for g in events])
    motion=np.diff(movement)
    length=sum(g.duration for g in events)
    run=accents(events)
    speed=np.clip(.33/max(.12,feel.recent),.4,2.)
    staccato=np.clip(.94-feel.gate,0.,.85)
    energy=float(np.clip(.29*speed+.18*staccato+.19*np.std(dynamics)+.22*np.clip(profile.level/.1,.34,1.23)
                            +.12*profile.drive+.1*profile.brightness,0.,1.))
    if last:
        energy=float(np.clip(energy+.14*np.clip(math.log((profile.level+.001)/(last.profile.level+.001)),-1.,1.),0.,1.))
    last_note=(events[-1].root if events[-1].root>=0 else max(events[-1].notes)%12)
    degree=(last_note-fresh.tonic)%12
    stress=.13 if degree==0 else .27 if degree in (3,4,7) else .61
    if len(motion):stress+=.18*float(np.clip(np.mean(motion[-3:])*.47,-1,1))
    stress+=.13*float(np.clip(dynamics[-1]-1,-.5,1))
    stress+=.11*(1.-fresh.weights[last_note])
    stress-=.09*float(events[-1].duration>1.3*feel.local)
    pressure=float(np.clip(stress,0,1))
    short=len(events)<3 or events[-1].t-events[0].t<.52
    detached=getattr(getattr(profile,'imprint',None),'stop',0.)
    noise=getattr(getattr(profile,'muting',None),'fraction',0.)
    rhythm_led=strummed and len(events)>=3 and (
        (feel.gate<.66 and detached>.27) or (detached>.46 and noise>.13))
    theme=idea
    if support:role='support'
    elif mode=='space' or short:role='echo-space'
    elif mode=='develop':role='develop'
    elif changed:role='listen-back'
    elif last and not last.complete:role='yield'
    elif rhythm_led and not (last and last.role=='groove' and connection>.62):role='groove'
    elif connection>.74 and last and last.role!='counterline':role='counterline'
    elif pressure>.50:role='resolve'
    elif context.count>=2 and connection<.61 and context.themes and last.role!='recall':role='recall'
    elif strummed and (len(run)<=1 or (last and last.role=='respond')):role='counterline'
    elif len(events)>6 and last and last.role=='respond':role='invite'
    else:role='respond'
    if role=='recall':
        theme=max(context.themes,key=lambda i:(affinity(i,idea)+.13*(i.origin<context.count-1)))
    elif role=='develop' and last and connection>.48 and last.idea.contour:
        theme=last.idea
    # Anchor the new voice within the hand. The highest open string often
    # rings through a whole chord progression, with melody in the middle.
    center=[np.percentile(g.notes,55.) if len(g.notes)>=3 else max(g.notes) for g in events]
    register=float(np.median(center))
    chord_width=float(np.median([len(g.notes) for g in events]))
    pedal=None
    if not strummed and len(events)>=5:
        common,count=Counter(max(g.notes) for g in events).most_common(1)[0]
        if count>=max(3,.315*len(events)) and np.ptp(movement)>=3:
            pedal=int(common)
    span=float(np.percentile(movement,91)-np.percentile(movement,9))
    ringing=float(np.clip(length/(events[-1].t-events[0].t+events[-1].duration+.01),.13,1.0))
    if last and not changed and connection>.42:
        register=.77*register+.23*float(np.median([np.percentile(g.notes,55.) for g in last.user]))
    return Intent(fresh,feel,idea,theme,context.count+1,role,support,strummed,
            energy,pressure,register,span,ringing,feel.local,connection,
            tuple(split_phrases(events,feel.local)),run,changed,pedal,float(detached),chord_width)
