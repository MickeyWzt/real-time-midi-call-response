"""Plan the outer voices and hands together on a measured recurring pulse.

All choices are notes on a guitar, never segments of the input. The two
hands can leave an independent bass ringing, use different inversions, make
a counterline above a shared voicing, or catch the next chord early.
"""
from __future__ import annotations
from dataclasses import replace,dataclass
from functools import lru_cache
import math
import numpy as np
from . import harmonic_plan,grips,relationship,nuance,stroke,ghost,shift
from .events import Touch
from .invention import Movement
from .strings import TUNING
from . import changeover,coordination,pressed

@dataclass(frozen=True)
class Step:
    time:float
    place:object
    group:int
    phase:int
    entry:bool
    duration:float
    following:float
    motion:object=None

def length(events,intent,mode):
    c=intent.cycle
    played=events[-1].t+events[-1].duration-events[0].t
    factor=1.16 if mode=='develop' else .62 if mode=='space' else .97
    # Replies to a short, unanswered rhythmic question need time to offer
    # a new direction. A very long loop can leave the human no opening.
    spoken=max(2.8,played*factor)
    return max(1,min(7,round(min(8.65,spoken)/c.period)))

def outline(events,intent,mode):
    c=intent.cycle
    times=length(events,intent,mode)
    work=[]
    lead=c.places[c.entry].offset
    duration=times*c.period
    n=len(c.places)
    for j in range((times+2)*n):
        turn,i=divmod(j+c.entry,n)
        p=c.places[i]
        t=p.offset+c.period*turn-lead
        if t>min(10.,duration+c.period*.66):break
        work.append((t,i,p))
    core=[a for a in work if a[2].voice!='brush']
    if len(core)<3:return (),(),()
    # Choose the release by strength, current phrase span, possible
    # sustain and the air before a new group of attacks.
    ideal=min(8.82,duration)
    if len([p for p in c.places if p.voice!='brush'])<=2 and c.entry!=0:
        ideal+=c.period*.36
    def closing(a):
        j,(t,i,p)=a
        tail=min(1.52,max(p.high,p.low))
        return (1.58*min(1.2,abs(t+.61*tail-ideal)/max(.6,c.period*.34))+
               .77*(p.voice=='low')+.35*(p.voice=='high')-.22*p.gain-.54*min(.8,c.advance(i))-
               .26*p.certainty-.38*(i==0 and c.period>1.75)+.41*(t<1.72)+.25*(p.width<.37))
    end=min(enumerate(core[2:28],start=2),key=closing)[0]
    sounded=[p for p in c.places if p.voice!='brush']
    if len(sounded)==2 and min(p.repeats for p in sounded)>=3:
        complete=[k for k,(t,i,p) in enumerate(core[:28]) if c.advance(i)>.57*c.period and k>=2]
        if complete:end=min(complete,key=lambda k:abs(core[k][0]+core[k][2].high-ideal))
    core=core[:end+1]
    # A quiet subdivision must not gradually fill in every repeat.
    # Apportion the uncertain positions by their frequency and strength.
    # Phase interleaving stops two neighbouring weak strokes vanishing
    # from the same cycle when an actual response needs a pickup.
    silent=set()
    for idx,p in enumerate(c.places):
        if p.voice=='brush' or p.certainty>=.675 or p.repeats<2:continue
        reaches=[k for k,(_,i,_) in enumerate(core) if i==idx]
        if len(reaches)<2:continue
        used=int(round(len(reaches)*np.clip(p.certainty/.935,.18,1.)))
        if used>=len(reaches):continue
        start=((intent.turn*.38197+idx*.71)%1.)
        desired=np.arange(len(reaches))*used/len(reaches)+start
        apply=np.floor(desired+used/len(reaches))>np.floor(desired)
        for k,present in zip(reaches,apply):
            if not present and k>0 and k<len(core)-1 and k-1 not in silent and k+1 not in silent:silent.add(k)
    core=[q for k,q in enumerate(core) if k not in silent]
    muted=[t for t in work if t[0]<core[-1][0] and t[2].voice=='brush']
    for j,p in enumerate(c.returns):
        t=(p.offset-lead)%c.period
        while t<core[-1][0]:
            if t>.084:muted.append((t,n+j,p))
            t+=c.period
    muted.sort(key=lambda item:item[0])
    # Allocate changes to audible accents. The harmonic clock may remain
    # slow across dozens of short plucks; it is separate from hand speed.
    count=len(core)
    last=core[-1][0]
    run=intent.harmonic_run
    intervals=np.diff([g.t for g in run])
    intervals=intervals[intervals>max(.52,1.23*intent.pulse)]
    pace=float(np.median(intervals)) if intervals.size else max(1.42,3.6*intent.pulse)
    rate=float(np.clip(pace,1.32,4.28))
    want=round((last+.54*intent.pulse)/rate)
    if mode=='develop':want+=1
    want=int(np.clip(want,2,min(5,max(2,(count+1)//2))))
    # Give the first pickup a line into the first harmonic anchor.
    slots=[0]
    for j in range(1,want):
        target=ideal*j/want
        choices=[]
        for k in range(slots[-1]+1,count-want+j+1):
            t,i,p=core[k];wait=t-core[k-1][0]
            reward=(.47*(i==0)+.26*p.gain+.14*p.certainty+.14*(p.voice=='both')
                +.40*min(1.,wait/intent.pulse)-.67*(wait<.24)-.48*(p.voice=='high')
                -.99*abs(t-target)/max(.61,intent.pulse*1.62))
            reward+=changeover.phase_value(c,i,t,pace)
            choices.append((reward,k))
        if choices:slots.append(max(choices)[1])
    projected=coordination.turns(c,core)
    if projected:slots=[0,*projected]
    elif coordination.pickup(c):
        points=[j for j,(_,i,_) in enumerate(core) if i==0 and j<count-1]
        if points:
            slots=[0,*points]
            if c.period>=3.1 and want>len(slots):
                extra=[]
                for j in points:
                    close=min([k for k in points if k>j]+[count])
                    options=[k for k in range(j+1,close-1) if core[k][2].voice in ('both','low')
                            and .39<(core[k][0]-core[j][0])/c.period<.68]
                    if options:
                        extra.append(min(options,key=lambda k:abs(core[k][0]-core[j][0]-c.period*.5)))
                slots=sorted(slots+extra[:max(0,want-len(slots))])
    steps=[]
    for j,(t,i,place) in enumerate(core):
        span=core[j+1][0]-t if j+1<count else max(.28,c.advance(i))
        nxt=min([q[0]-t for q in muted if q[0]>t]+[span])
        steps.append(Step(t,place,int(np.searchsorted(slots,j,side='right')-1),i,
                          j in slots,span,nxt))
    return tuple(steps),tuple(muted),tuple(slots)

@lru_cache(2048)
def choices(h,thumb):
    # Allow a sparse shell on a fingerstyle guitar: root, third, seventh
    # are frequently played with an intervening string left untouched.
    rows={}
    for shape in grips.palette(h.root,h.quality):
        strings=shape.strings
        for pick in (strings,strings[:-1],strings[1:]):
            if len(pick)<3:continue
            if len({p%12 for s,p in pick})<min(len(h.notes),3):continue
            rows.setdefault(pick,None)
        if thumb and len(strings)>=4:
            for j in range(1,len(strings)-1):
                z=strings[:j]+strings[j+1:]
                if len(z)>=3 and len({p%12 for s,p in z})>=3:rows.setdefault(z,None)
    if not rows:
        for g in grips.palette(h.root,h.quality):rows[g.strings]=None
    a=list(rows)
    lo=np.array([r[0][1] for r in a]);hi=np.array([r[-1][1] for r in a])
    reach=[tuple(p-TUNING[s] for s,p in u if p>TUNING[s]) for u in a]
    pos=np.array([min(v,default=0) for v in reach])
    span=np.array([max(v,default=0)-min(v,default=0) for v in reach])
    lost=np.array([len(h.notes)-len({p%12 for s,p in v}) for v in a])
    quality=np.array([not ((h.notes[1] in {p%12 for s,p in v}) and (h.notes[-1] in {p%12 for s,p in v})) for v in a])
    width=np.array([len(s) for s in a])
    root=lo%12==h.root
    # Omitted fifths are cheaper than missing the harmony-defining pitches.
    base=.31*lost+.73*quality+.087*span+.037*pos+1.27*(~root)
    return tuple(a),lo,hi,pos,width,base

def choose_path(spec,harmonies,events,intent,variant,rng):
    """Dynamic programming over physical top, bass and hand positions.

    The sub-phrases can develop a countermelody through changing voicings
    even while an underlying chord is held across the passage.
    """
    c=intent.cycle
    hi=np.percentile([max(g.notes) for g in events if g.multi],55)
    lo=np.percentile([min(g.notes) for g in events if g.multi],32)
    center=np.clip(hi,55.,75.);bass=np.clip(lo,40.,57.)
    target=np.clip(intent.chord_width,3.,5.6)
    if c.thumb:target=np.clip(target,3.,4.)
    multi_level=(not c.thumb and len(spec)>=8 and
        sum(v.place.repeats>=2 and v.place.connected<.62 for v in spec)>=4)
    last=events[-1]
    previous=(np.array([min(last.notes)]),np.array([max(last.notes)]),
               np.array([min((p-TUNING[s] for s,p in last.strings if p>TUNING[s]),default=0)]))
    scores=np.zeros(1)
    layers=[];prev=None
    seed=intent.theme.contour
    contour=np.cumsum(np.r_[0,np.clip(seed,-5,5)])
    contour=contour-contour.mean()
    sign=(-1. if variant%2 else 1.)
    for j,v in enumerate(spec):
        h=harmonies[v.group];p=v.place
        pool,low,top,neck,width,base=choices(h,c.thumb)
        if not pool:return None
        frac=v.time/max(.15,spec[-1].time)
        # A connected reply may answer the direction of the theme or
        # answer its question in the opposite direction.
        shape=float(np.interp(frac,np.linspace(.0,1.,len(contour)),contour))
        path=sign*(.68*shape+1.98*(1.-abs(2.*frac-1.)))
        goal=center+path
        need=target
        if p.voice=='both' and p.width<.397:need=max(3.,target-.97)
        local=(.124*abs(top-goal)+.119*abs(low-bass)+.48*abs(width-need)+base)
        if v.entry:local+=1.26*(low%12!=h.root)
        if multi_level and p.strokes and not p.slide:
            # Do not invert a low, resonant stroke into an all-treble
            # grip merely because the high string makes a nice melody.
            include=float(np.mean([s[0] for s in p.strokes]))
            local+=include*(.28*np.maximum(.0,low-50.)+.48*(width<4))
        if p.slide:
            valid=np.array([all(1<=n-TUNING[s]-p.slide<=21 and n>TUNING[s] for s,n in g) for g in pool])
            if valid.any():local+=18.*(~valid)
        if j==len(spec)-1:
            local+=.63*(low%12!=h.root)+.22*(top%12!=h.root)
        # A finger may move within a held shape. Penalise an implausible
        # wholesale leap on an actual sixteenth-note pickup.
        pl,pt,pn=previous
        diff=lambda a,b:abs(a[:,None]-b[None,:])
        travel=diff(pn,neck)
        pitch=diff(pt,top);steps=diff(pl,low)
        dt=spec[j-1].duration if j else .52
        shift=4.3+max(0.,dt-.18)*11.
        trans=(.098*steps+.116*pitch+.121*travel+.46*np.maximum(.0,travel-shift)
              +.22*np.maximum(.0,pitch-6.))
        if j:
            same=h==prev
            if same:
                # Within a grip, reaching one moving voice is possible. A
                # faster rake should not displace all the other fingers.
                trans+=(.188+max(.0,.31-dt)*4.)*(steps+travel)
                if dt>.28 and v.place.voice=='both':
                    trans-=.524*((pitch>0)&(pitch<=3)&(steps<=2))
                elif dt<.207:trans+=.58*(pitch>0)
            else:
                trans-=.32*((pitch>0)&(pitch<=3))
                trans+=.32*((pitch==0)&(steps==0))
        else:
            trans*=.62
            if c.thumb:local+=.27*(width>=5)
        grid=scores[:,None]+trans
        which=grid.argmin(0)
        scores=grid[which,np.arange(len(pool))]+local-.31*rng.gumbel(size=len(pool)).clip(-1.8,2.43)
        layers.append((which,pool))
        previous=low,top,neck;prev=h
    index=int(scores.argmin())
    route=[]
    for link,pool in reversed(layers):
        route.append(pool[index]);index=int(link[index])
    answer=tuple(reversed(route))
    return answer,float(scores.min()/len(answer))

def split_grip(grip,step,h,style,ending):
    if step.motion:
        from . import righthand
        return righthand.reach(grip,step,h,style,ending)
    role=step.place.voice
    if role=='low':
        # Root or a walking fifth on a lower string, not a full chord.
        options=[(s,p) for s,p in grip if s<=2 and p%12 in (h.root,(h.root+7)%12)]
        return ((options[0] if options else grip[0]),)
    if role=='high':
        return grip[-(3 if len(grip)>=5 and step.place.width>.44 else 2):]
    if style and len(grip)>3 and step.place.width<.64 and not ending:
        return (grip[0],)+grip[-2:]
    if step.place.width<.29 and not ending and len(grip)>=3:return grip[-2:]
    return grip

def scored(events,intent,context,spec,slots,rng,seed=0):
    c=intent.cycle
    hold=coordination.handover(c,spec,slots,intent.harmonic_run)
    last=intent.harmonic_run[-1] if hold else None
    if hold and last.quality not in harmonic_plan.changes.QUAL:hold=False
    paths=harmonic_plan.options(intent,context,len(slots)-int(hold),rng,count=10)
    if hold:
        prefix=harmonic_plan.chord(last.root,last.quality)
        paths=[(score,(prefix,)+path) for score,path in paths]
    pool=[];summaries=[];rank=[]
    seated=c.fingering and c.fingering.active
    neck=[];positions=[]
    for variant,(harmonic,harmonies) in enumerate(paths):
        choice=(pressed.moves(spec,harmonies,intent,variant,rng,hold) if seated else
                choose_path(spec,harmonies,events,intent,variant,rng))
        if choice is None:continue
        route,cost=choice
        row=[];outer=[]
        for j,v in enumerate(spec):
            p=v.place;h=harmonies[v.group]
            last=j==len(spec)-1
            shape=split_grip(route[j],v,h,c.thumb,last)
            rate=max(.07,v.duration)
            length=p.low if p.voice=='low' else p.high
            direction=None if c.thumb or len(shape)<2 or (len(shape)<3 and p.width<.47) else p.up>=.5
            row.append(Movement(v.time/intent.pulse,rate/intent.pulse,max(n for _,n in shape),
                h,len(shape)>1,p.gain,min(1.15,length/rate),.0,direction,p.certainty,last,True,shape))
            if p.voice!='low':outer.append(row[-1].pitch)
        top=np.array(outer)
        if not len(top):continue
        motion=abs(np.diff(top))
        spread=min(5.,float(np.ptp(top)))
        music=.68*float(np.mean((motion>0)&(motion<=4))) if len(motion) else .0
        music+=.12*spread-.094*max(.0,float(np.ptp(top))-8.)
        music-=.84*(len(set(top))<2 and len(top)>=3)
        music-=.30*float(len(set(harmonies))==1)
        names=[g.root for g in harmonies]
        old=[g.root for g in intent.harmonic_run]
        if len(old)>=2:
            if names==old:music-=3.6
            elif len(set(names)-set(old))==0 and len(set(old))<=2:music-=1.03
            if np.array_equal(np.diff(names)%12,np.diff(old)%12):music-=.55
            if len(set(old))>=3 and len(names)>=3:
                music-=1.18*(set(names)<=set(old[-2:]))
                music-=.59*sum(names[j-3:j-1]==names[j-1:j+1] for j in range(3,len(names)))
                music-=.78*(set(names)<=set(old))
        low_notes=[min(p for s,p in m.voicing) for m,v in zip(row,spec) if v.place.voice=='both']
        if len(set(low_notes))==1 and len(set(names))>=2:music-=.88
        if context.last:
            for turn in context.turns[-4:]:
                anchor=[g.root for g in turn.response if g.root>=0]
                if anchor and anchor[0]==harmonies[0].root:music-=.54
        rank.append(.75*harmonic/max(1,len(harmonies))-.62*cost+music)
        neck.append([pressed.frets(route[i]) for i in slots])
        positions.append(route)
        pool.append(row);summaries.append([a.name for a in harmonies])
    if not pool:return None
    melody=None
    if seated:
        from . import ornaments
        pool,melody=ornaments.play(pool,positions,spec,events,intent,context,seed)
        if melody:
            for j,q in enumerate(melody):
                line=np.asarray(q['top'])
                motion=np.diff(line)
                rank[j]+=.68*np.mean((abs(motion)>0)&(abs(motion)<=4))
                rank[j]-=.13*max(0,q['departures']-len(spec)*.53)
                rank[j]-=.61*(q['departures']==0 and np.ptp(line)<5.)
    relation=relationship.judge(events,intent,context,pool)
    rank=np.asarray(rank)+.33*np.clip(relation-np.mean(relation),-1.38,1.38)
    chosen=int(rank.argmax())
    info=dict(proposed=len(pool),selected=chosen,style='fingerstyle' if c.thumb else 'rhythm',
            continued_grip=bool(hold),change_slots=list(map(int,slots)),
            harmonies=summaries[chosen],shape_costs=np.round(rank,4).tolist(),
            continuation_scores=relation.round(4).tolist(),model=harmonic_plan.changes.MODEL,
            expressive_timing=nuance.MODEL,right_hand=stroke.MODEL)
    if seated:info['left_hand']=neck[chosen]
    if melody:info['upper_part']=melody[chosen]
    return pool[chosen],info

def perform(row,spec,events,intent,profile,rng,seed,hand=None,carry=False):
    c=intent.cycle
    delta,db,gate=nuance.realize(row,[m.voicing for m in row],events,intent,seed)
    timed=np.array([v.time for v in spec])
    dt=delta-delta[0]
    drift=np.clip(.23+.29*(1.-c.confidence)+c.delay*7.,.18,.63)
    keep=.13 if c.confidence>.78 else .23
    t=timed+np.clip(dt*drift,-.023,.023)
    t=np.maximum.accumulate(t-np.arange(len(t))*.073)+np.arange(len(t))*.073
    rel=np.clip(np.exp(.27*db),.73,1.27)
    last=[None]*6
    result=[]
    for j in range(len(row)-1,-1,-1):
        m=row[j];v=spec[j];p=v.place;shape=m.voicing
        w=len(shape);final=m.finish
        span=t[j+1]-t[j] if not final else v.duration
        rhythm=min(span,v.following)
        # Repeated brushes often carry a deliberately lighter backstroke.
        # Keep this heard contrast above the sampled expressive residual.
        influence=.78 if c.thumb else .52
        contrast=1.01 if c.thumb else 1.27
        gains=float(np.clip(.94*p.gain**contrast*rel[j]**influence*(1.042 if v.entry else 1.),.49,1.49))
        if v.motion:
            gains=float(np.clip(gains**.39*(v.motion.intensity*(w/3.6)**.26)**.61,.21,1.54))
        if c.fingering and c.fingering.active:
            gains=float(np.clip(gains*m.level/max(.15,p.gain),.19,1.54))
        tail=max(p.high,p.low)
        action='strum' if m.up is not None and w>2 else 'double' if w==2 else 'finger'
        lift=1.+keep*(float(gate[j])-.8)
        lengths=[]
        for k,(s,pitch) in enumerate(shape):
            low=k==0 and v.place.voice!='high'
            length=p.low if low else p.high
            if length>=v.duration*.94 or (p.width>.62 and length>.77*c.advance(v.phase)
                    and v.duration>1.32*c.advance(v.phase) and intent.ringing>.74):
                length=max(length,span*.98)
            if low and c.thumb and not final and spec[j+1].place.voice=='high':
                length=max(length,span+min(.27,spec[j+1].place.high))
            length=length*lift
            if not final and p.connected>.54 and p.width>.57 and length>.61*min(span,c.advance(v.phase)):
                length=max(length,span*.997)
            if v.following+.04<v.duration:length=min(length,rhythm*.92)
            if final:
                closing=.59 if intent.detached>.55 else 1.02
                length=max(length,min(1.34,max(.195,intent.pulse*closing)))
            elif not c.thumb:length=min(length,span)
            elif spec[j+1].group!=v.group:length=min(length,span)
            if last[s] is not None:length=min(length,last[s]-t[j])
            last[s]=t[j]
            lengths.append(float(np.clip(length,.056,2.21)))
        direction=m.up
        spread=min(.47*min(lengths),.38*span,p.brush*(.89 if c.thumb else 1.07)) if w>=2 else .0
        root=m.harm.root if w>=3 and all(n%12 in m.harm.notes for s,n in shape) else -1
        quality=m.harm.quality if root>=0 else ''
        result.append(Touch(float(t[j]),float(max(lengths)),shape,gains,direction,float(spread),
                     root,quality,action,dynamics=(1.,)*w,string_hold=tuple(lengths)))
    prepared=stroke.perform(list(reversed(result)),events,intent,rng)
    for j,g in enumerate(prepared[:-1]):
        v=spec[j].place
        if c.thumb or v.connected<.48 or v.width<.54 or spec[j].following+.035<spec[j].duration:continue
        after=prepared[j+1]
        dt=after.t-g.t
        attached={s:(p,z) for (s,p),z in zip(after.strings,after.offsets)}
        release=[]
        for (s,p),held in zip(g.strings,g.string_hold):
            same=s in attached and attached[s][0]==p
            if same and held>dt*.71:
                held=dt+attached[s][1]
            elif held>dt*.81 and v.connected>.63:
                held=max(held,dt-min(.054,.13*dt))
            release.append(float(held))
        prepared[j]=replace(g,string_hold=tuple(release),duration=max(release))
    if not c.thumb:
        from . import sweep_touch
        prepared=sweep_touch.contact(prepared,spec)
        if hand:
            from . import strata
            prepared=strata.perform(prepared,spec,hand,carry)
        prepared=changeover.perform(prepared,spec,c)
    for j,g in enumerate(prepared):
        v=spec[j].place
        if not v.slide or not g.multi:continue
        if not all(1<=n-TUNING[s]-v.slide<=21 and n>TUNING[s] for s,n in g.strings):continue
        motion=shift.paths(g.strings,v.slide,v.arrival,g.duration,g.offsets)
        if motion:prepared[j]=replace(g,articulation='moving-chord',pitch_paths=motion)
    if c.thumb:
        for j,g in enumerate(prepared):
            if len(g.strings)<2:continue
            # Pinched fingers meet independently: no forced pick direction.
            dt=min(spec[j].place.brush,.023,g.duration*.32)
            center=np.sort(rng.uniform(.15,.98,size=len(g.strings)-1))
            if len(center)>=2 and rng.random()<.47:center=center[::-1]
            onset=np.r_[0.,center*dt]
            gain=np.array(g.dynamics)
            gain*=np.linspace(1.04,.89,len(gain))
            prepared[j]=replace(g,spread=float(onset.max()),up=None,offsets=tuple(map(float,onset)),dynamics=tuple(map(float,gain)))
    return shift.entrance(prepared,spec,c)

def arrange(events,profile,intent,context,mode,seed):
    c=intent.cycle
    if c is None:return None
    rng=np.random.default_rng([919845,int(seed),intent.turn])
    spec,muted,slots=outline(events,intent,mode)
    if not spec:return None
    layout=None
    if c.coordination:
        from . import righthand
        spec,muted,slots,layout=righthand.breathe(spec,muted,slots,intent,seed)
        if profile.family=='steel' and layout and c.coordination.signature:
            from . import hand_range
            spec=hand_range.widths(spec,c.coordination.signature,c.thumb)
    result=scored(events,intent,context,spec,slots,rng,seed)
    if result is None:return None
    row,info=result
    if layout:info['motion']=layout
    from . import strata
    carry=info['continued_grip']
    hand=None if layout else strata.realize(spec,c,carry,seed,intent.turn)
    played=perform(row,spec,events,intent,profile,rng,seed,hand,carry)
    if profile.family=='steel' and layout:
        from . import damp_hand
        played=damp_hand.perform(played,spec,seed,intent.turn,c.thumb)
        info['release_model']=damp_hand.MODEL
        info['release_range']=damp_hand.fret_pressure.MODEL
    if info.get('upper_part'):
        from . import ornaments
        played=ornaments.emphasize(played,spec,info['upper_part'],c.thumb)
    if profile.family=='steel' and layout and c.coordination.signature:
        from . import hand_range
        played=hand_range.humanize(played,spec,c.coordination.signature,c.thumb)
        info['hand_forecast']=dict(model=hand_range.predictor.MODEL,
            ranges=np.round(c.coordination.signature,3).tolist())
    if hand:info['right_hand_plan']=hand
    taps=[];times=[p.t for p in played]
    for n,(t,i,p) in enumerate(muted):
        j=int(np.searchsorted(times,t)-1)
        if j<0 or j+1>=len(times):continue
        rest=times[j+1]-t
        if t-times[j]<.091 or rest<.079:continue
        sweep=played[j].multi and not c.thumb
        if n+1<len(muted):rest=min(rest,muted[n+1][0]-t)
        height=min(p.gain*(.92 if p.rub else .62),.329)
        size=float(np.clip(min(rest-.012,p.high*.94),.048,.162))
        direction=not taps[-1].up if taps and t-taps[-1].at<.255 else not played[j].up
        if sweep:
            height*=float(np.clip(.83+.23*played[j].gain+.087*(not direction)+rng.normal(0.,.058),.71,1.23))
            if p.rub:
                # Motion out of the preceding grip and tension into the
                # next accent describe a single hand, including quiet hits.
                u=(t-times[j])/(times[j+1]-times[j])
                lift=int(played[j].strings[-1][0])-int(played[j+1].strings[-1][0])
                breath=(1.-u)*played[j].gain+u*played[j+1].gain
                deep=spec[j+1].entry and played[j].root!=played[j+1].root
                height*=float(np.clip(.72+.29*breath+.064*lift-.19*deep*u,.61,1.25))
                if i>=len(c.places):height*=1.31
            t+=float(np.clip((played[j].t-spec[j].time)*.48+rng.normal(0.,.0035),-.009,.009))
        taps.append(ghost.Tap(float(t),float(height),p.dull if p.rub else .34,size,
             float((t-times[j])/(times[j+1]-times[j])),j,sweep,bool(direction),p.rub))
    missing=sum(len(m.voicing)-len(g.strings) for m,g in zip(row,played))
    if profile.family=='steel' and layout and 'left_hand' in info and mode!='space':
        from . import other_hand
        played,taps=other_hand.perform(played,taps,spec,row,info,events,intent)
    info['muted_contacts']=[t.public() for t in taps]
    info['cycle']=c.public()
    info['missed_strings']=missing
    return played,info,tuple(taps)
