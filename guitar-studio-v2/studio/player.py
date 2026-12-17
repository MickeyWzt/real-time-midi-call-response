"""Right-hand timing, left-hand reach and continuous per-string expression."""
from __future__ import annotations
from dataclasses import dataclass,replace
import math
import numpy as np
from .events import Touch
from .strings import TUNING
from .tonal import chord_for
from .harmony import by_chord
from .language import artist
from .dialogue import Context,understand
from .invention import draw
from . import expression,ghost,nuance,stroke

MODES=('answer','space','develop')

@dataclass(frozen=True)
class Score:
    gestures:list
    intent:object
    mode:str
    seed:int
    search:dict
    ghosts:tuple=()
    @property
    def key(self):return self.intent.key.name
    @property
    def beat(self):return self.intent.feel.local
    @property
    def backing(self):return self.intent.support

def playable(strings):
    from .grips import possible
    return possible(strings)

def position(strings):
    return min((p-TUNING[s] for s,p in strings if p>TUNING[s]),default=0)

def _options(m,accompany,dyad,pair=False):
    if m.stroke:
        grips=by_chord()[m.harm.root,m.harm.quality]
        keys=[]
        for g in grips:
            if not playable(g.strings):continue
            keys.append(g.strings)
            if len(g.strings)>=5:
                for short in (g.strings[:-1],g.strings[1:]):
                    if len({n%12 for s,n in short})==len(m.harm.notes):keys.append(short)
        if keys:return tuple(dict.fromkeys(keys))
    choices=[((s,m.pitch),) for s,p in enumerate(TUNING) if p<=m.pitch<=p+22]
    if dyad or accompany or pair:
        for choice in tuple(choices):
            s,p=choice[0]
            for i in range(6):
                if i==s:continue
                for d in ((-3,-4,-5,-7,-8,-9,-12,-15,-16) if i<s else (3,4,5,7,12)):
                    n=p+d
                    if n%12 not in m.harm.notes or not TUNING[i]<=n<=TUNING[i]+19:continue
                    option=tuple(sorted([(i,n),(s,p)]))
                    if playable(option):choices.append(option)
    return tuple(choices)

def fingering(moves,intent,events,rng):
    """Jointly select playable strings, avoiding a new fretboard search at each attack."""
    positions=[position(g.strings) for g in events]
    center=float(np.clip(np.median(positions),0,12))
    pairs=sum(len(g.notes)==2 for g in events)/len(events) if len(events)>=3 else 0.
    first=events[-1].strings
    levels=[(first,)]
    costs=np.array([0.])
    links=[]
    for j,m in enumerate(moves):
        optional=m.weight>.66 and m.gap>=.5 and not m.stroke and (
            (intent.strummed and rng.random()<.35) or (intent.role in ('develop','counterline') and rng.random()<.18))
        strong=intent.support or (pairs>.33 and (j==0 or m.finish or rng.random()<.5))
        options=_options(m,intent.support,optional,strong)
        if not options:raise ValueError('当前音域没有适合的指法。')
        values=np.empty((len(options),len(levels[-1])))
        for k,u in enumerate(options):
            pos=position(u);hand=dict(u)
            pref=.24*abs(pos-center)+.08*pos
            if len(u)==1:
                pref+=1.82*strong+.75*optional
                if pos==0:pref-=.38
            elif len(u)==2:
                pref+=.17*max(0,abs(u[0][1]-u[1][1])-9)+.18*(u[1][0]-u[0][0])
                pref-=.34*(u[-1][1]==m.pitch)
            else:
                width=3.7 if intent.support else max(3.5,min(5.8,intent.chord_width))
                if not m.finish and (m.up or m.weight<.43):width=max(3.1,width-1.65)
                elif m.finish or m.weight>.66:width=min(6.,width+.38)
                pref+=.64*abs(len(u)-width)+.128*abs(u[-1][1]-m.pitch)
                pref+=.31*(u[0][1]%12!=m.harm.root)
                if m.up:pref+=.33*(5-u[-1][0])
            for i,w in enumerate(levels[-1]):
                shared=sum(1 for s,p in w if hand.get(s)==p)
                old=position(w)
                rate=max(.21,moves[j-1].gap*intent.pulse) if j else .6
                jump=(abs(pos-old) if old and pos else max(0,abs(pos-old)-2))
                pen=.14*jump+.90*max(0.,jump-3.8-6*rate)-.29*shared
                if len(u)>2 and len(w)>2:pen+=.48*(u==w)
                if len(w)==len(u)==1:
                    stride=abs(w[0][0]-u[0][0]);delta=abs(w[0][1]-u[0][1])
                    pen+=.17*stride+.67*(stride>2 and rate<.235)
                    if stride==0 and delta<=3 and j:pen-=.26
                values[k,i]=costs[i]+pref+pen
        links.append(np.argmin(values,axis=1))
        costs=np.min(values,axis=1)
        levels.append(options)
    idx=int(costs.argmin())
    out=[]
    for layer,link in zip(reversed(levels[1:]),reversed(links)):
        out.append(layer[idx]);idx=int(link[idx])
    return list(reversed(out))

def held_positions(moves,events,chosen,intent,rng):
    """Find a playable inner voice beneath each strum or partial chord.

    A right-hand change does not require the guitarist to let go of the chord.
    Search for a ringing tone, a nearby decoration or a bass response as the
    hand returns. Scores refer to the currently held fingering.
    """
    if not intent.strummed and not intent.support:return chosen
    result=list(chosen)
    links=[j for j,m in enumerate(moves) if m.stroke and len(chosen[j])>=3]
    if not links:return chosen
    single=0
    for j,m in enumerate(moves):
        if j in links:
            single=0
            continue
        near=[i for i in links if moves[i].harm==m.harm]
        if not near:continue
        i=min(near,key=lambda a:abs(j-a)+.22*(a>j))
        hand=chosen[i]
        if intent.role in ('counterline','invite') and len(moves)>=4 and abs(i-j)>1:continue
        options=[]
        prev=result[j-1] if j else events[-1].strings
        for s,p in hand:
            for shift in (-2,-1,0,1,2):
                pitch=p+shift
                if shift:
                    if abs(pitch-m.pitch)>2 or not intent.key.weights[pitch%12]>.57:continue
                    alt=tuple((a,pitch if a==s else b) for a,b in hand)
                    if not playable(alt):continue
                exact=pitch==m.pitch
                common=(s,pitch) in hand
                lowest=hand[0]==(s,pitch)
                value=.174*abs(pitch-m.pitch)-.48*exact-.73*common
                if j==0 or m.weight>.57 and single==0:
                    value-=1.75*lowest+1.07*(pitch%12==m.harm.root)
                if len(prev)==1:
                    value+=2.92*(pitch==prev[0][1])+.16*abs(s-prev[0][0])
                if single>0:value+=.44*lowest
                value+=.25*rng.normal()
                options.append((value,((s,pitch),)))
        if options:
            best=min(options)[1]
            # Keep a deliberately harmonized double stop if compatible with
            # the current grip, otherwise articulate the inner line alone.
            if not (len(chosen[j])==2 and all(a in hand for a in chosen[j])):
                result[j]=best
        single+=1
    return result

def let_ring(out,moves,intent,profile,rng):
    """Estimate real string releases independently from the next onset."""
    if len(out)<2:return out
    held=[]
    end=out[-1].t+out[-1].duration
    for j,g in enumerate(out):
        next_g=out[j+1] if j+1<len(out) else None
        durations=[]
        gate=g.duration/max(.060,next_g.t-g.t) if next_g else 1.
        for s,p in g.strings:
            d=g.duration
            open_string=TUNING[s]==p
            flow=gate>.69 and intent.detached<.48
            joining=next_g and next_g.articulation in ('hammer','pull-off','slide') and s in dict(next_g.strings)
            if joining:
                # The note preceding a slur must actually reach the finger change.
                d=next_g.t-g.t
            elif next_g and flow and g.articulation not in ('dead','palm-mute','bend'):
                for k in range(j+1,min(j+5,len(out))):
                    n=out[k];at=n.t-g.t
                    if at>d+.13:break
                    target=dict(n.strings)
                    if s in target:
                        # Damp the old vibration before the same string is
                        # excited again. Neighbouring strings can continue.
                        d=max(.045,min(d,at-(.025 if target[s]!=p else .011)))
                        break
                    # The fretting hand is not the only way to stop an open
                    # bass. A moving melodic line on adjacent low strings
                    # is normally silenced with the side of the picking hand.
                    other=tuple(target.values())
                    cross=any(abs(p-q)<=2 or (min(p,q)<49 and abs(p-q)<5) for q in other)
                    single_line=not intent.strummed and not g.multi and g.articulation!='finger'
                    drone=(p==intent.pedal and intent.ringing>.84 and min(other)>=p+7)
                    if cross or (single_line and not drone and (p<=52 or intent.ringing<.79)):
                        d=max(.045,min(d,at-(.031 if p<=52 else .013)))
                        break
                    if moves[k].harm!=moves[j].harm and (
                            p%12 not in moves[k].harm.notes or not open_string):break
                    if p%12 not in moves[k].harm.notes:break
                    if not playable(tuple(sorted((*n.strings,(s,p))))):break
                    if not (open_string or intent.strummed or g.articulation=='finger'):break
                    if n.articulation in ('palm-mute','dead'):break
                    d=max(d,min(at+n.duration*rng.uniform(.76,1.04),2.85))
            if len(g.strings)>1 and j+1<len(out):
                # Shared left hand release. An earlier damping decision is
                # a hard boundary even when the hand rolls off the strings.
                d*=rng.uniform(.955,1.) if gate>.65 else rng.uniform(.885,1.)
            durations.append(float(np.clip(d,.046,max(.046,end-g.t))))
        held.append(replace(g,string_hold=tuple(durations)))
    return held

def timeline(moves,intent,delay):
    f=intent.feel
    position=np.array([m.pos for m in moves])
    a=np.array([m.weight for m in moves])
    life=np.array([m.express for m in moves])
    # The phase offsets are correlated, not a random jitter on every note.
    # Beat position stays monotonic and does not accumulate quantization error.
    pace=f.local
    total=max(1.,position[-1])
    played=position/total
    elasticity=np.clip(f.spread/pace,.013,.073)
    warp=pace*position*(1.+.26*f.motion*(1.-played*.75))
    swing=(f.swing-.5)*np.maximum(0.,1.-abs((position%1)-.5)*4.)
    if not moves[0].shaped:warp+=swing*pace
    phrasing=(.5-np.cos(played*2*np.pi)*.5)*pace*elasticity
    life=np.clip(life,-.06,.06)*pace*.69
    width=1. if f.kind!='unmetered' else 1.8
    # The same sampled flow changes hand placement, strength and release.
    # The first attack is on the handoff clock; later movement is not an
    # accumulating random walk, even when the phrase contains a long rest.
    weight=.47 if intent.support else .81
    movement=.58*life+.58*width*phrasing+.006*(1.-a)+weight*delay
    # Estimate the player's push on short contacts and drag on long
    # ones. Transfer a local tendency, not the exact sequence of mistakes.
    if len(f.units)>3:
        units=np.asarray(f.units)
        res=np.clip(np.asarray(f.residual),-.105*pace,.105*pace)
        res-=np.mean(res)
        nearby=np.exp(-.5*((np.asarray([m.gap for m in moves])[:,None]-units)/.185)**2)
        learned=(nearby@res)/np.maximum(nearby.sum(1),1.)
        path=np.cumsum(np.r_[0.,learned[:-1]])
        path-=np.interp(position,[0.,total],[0.,path[-1]])
        movement+=np.clip(path,-.062*pace,.062*pace)*.72
    motion=movement-movement[0]
    if moves[0].shaped:motion*=.55
    left=np.diff(warp,prepend=warp[0]-.5)
    right=np.diff(warp,append=warp[-1]+.5)
    warp+=np.clip(motion,-np.minimum(.078,.29*left),np.minimum(.088,.29*right))
    # When the original was elastic, let the penultimate note lean into the release.
    if len(moves)>3 and not intent.support:
        warp[-1]+=.54*f.spread*(1.+intent.ringing)
    return np.maximum.accumulate(warp-np.arange(len(warp))*.073)+np.arange(len(warp))*.073

def play(moves,events,intent,profile,rng,seed=0):
    from . import fingers as hand
    measured=hand.measured(events,intent)
    if all(m.voicing for m in moves):
        chosen=[m.voicing for m in moves]
    else:chosen=held_positions(moves,events,fingering(moves,intent,events,rng),intent,rng)
    delay,power,gates_learned=nuance.realize(moves,chosen,events,intent,seed)
    clock=timeline(moves,intent,delay)
    is_electric=profile.family=='electric'
    ordered=[g.spread for g in events if g.spread>.002]
    roll=float(np.clip(np.median(ordered) if ordered else .035,.014,.078))
    names=[g.articulation for g in events]
    bends=[g for g in events if g.articulation=='bend-like']
    slides=[g for g in events if g.articulation=='slide-like']
    vibrato=any('vibrato' in g.articulation and g.duration>=.46 for g in events)
    details=expression.characteristics(events)
    ornament=next((k for k in names if k in ('tremolo','trill')),None)
    gates=[min(1.,g.duration/max(.08,t.t-g.t)) for g,t in zip(events,events[1:])]
    staccato=(len(gates)>1 and np.median(gates)<.63) or intent.detached>.51
    short_gaps=[v for v in gates if v<.73]
    brief=float(np.median(short_gaps)) if short_gaps else .54
    levels=np.asarray([g.gain for g in events])
    low_power=np.percentile(levels,12)
    high_power=np.percentile(levels,88)
    contrast=float(np.clip((high_power-low_power)*2.1,.64,1.50))
    peaks=np.array([m.level for m in moves])
    if len(moves)>=3:
        # A player can lean on the peak of a line even if the learnt head
        # is uncertain and predicts a conservative mean velocity.
        reach=(np.arange(len(moves))+.5)/len(moves)
        top=float(np.clip(np.argmax(peaks)/len(moves),.32,.74))
        lift=np.exp(-.5*((reach-top)/.186)**2)
        accents=(peaks-peaks.mean())*np.clip(.148*contrast/max(.038,np.std(peaks)),.88,1.88)
        peaks=np.clip(peaks.mean()+accents+.13*(lift-lift.mean()),.42,1.51)
    # Local notes have their own weight without defeating the composed arc
    # or over-accenting quiet material. The performer sets the useful range.
    peaks=peaks*np.exp(.41*power)
    if len(peaks)>1:
        spread=float(np.std(np.log(np.maximum(.24,peaks))))
        maximum=float(np.clip(.063+.79*profile.damping.scatter,.135,.313))
        amount=float(min(1.,maximum/max(.035,spread)))
        peaks=peaks.mean()*(peaks/peaks.mean())**amount
        if measured:
            # Maintain an accent on the approach without a sudden leap
            # in loudness just because a second string is added.
            v=np.log(peaks.clip(.15))
            local=np.convolve(np.pad(v,(1,1),mode='edge'),[.31,.38,.31],'valid')
            peaks=np.exp(.78*v+.22*local+np.clip(.5*(local-v),-.084,.084))
            if len(peaks)>3:
                peaks[-2]=min(peaks[-2],1.32*np.median(peaks))
                peaks[-1]=max(peaks[-1],.76*min(peaks[-2],np.median(peaks)))
    drive=profile.drive
    low=max(g.notes[0] for g in events)<=53
    out=[]
    for i,(m,fingers,t) in enumerate(zip(moves,chosen,clock)):
        gap=clock[i+1]-t if not m.finish else m.gap*intent.pulse
        # Relative change from the hand model. A choked reply remains
        # choked even when the training player used a longer pedal.
        natural=float(gates_learned[i])
        ring=m.ring*(1.+.45*np.clip(natural-.91,-.5,.45))
        if intent.detached<.29 and not intent.support:
            ring=.74*ring+.26*natural
        if m.shaped:
            ring=.90*m.ring+.10*natural
            if m.ring>=.874 and not m.finish:ring=max(.946,ring)
        span=float(np.clip(gap*ring,.065,2.42))
        if m.finish:
            span=float(np.clip(max(.61,1.41*intent.pulse,.74*events[-1].duration)
                      *(.76+.38*intent.ringing),.53,2.46))
            if intent.support:span=min(span,.75*intent.pulse)
            if staccato and intent.role!='develop':span*=.76
            if intent.detached>.39 and events[-1].duration<.35 and intent.role!='develop':
                span=min(span,max(.23,.85*intent.pulse))
        up=None;spread=0.
        w=len(fingers)
        articulation='pick';path=();colors=();contacts=();root=-1;q=''
        gain=float(peaks[i])
        if not m.finish:
            if (not m.shaped and m.gap>=1.35*intent.feel.density and not intent.support and
                    (intent.role=='echo-space' or intent.ringing<.83)):
                span=min(span,gap*float(np.clip(.53+.16*m.weight+.08*intent.ringing,.41,.82)))
            if staccato and span/gap<.59 and not m.shaped:
                span=max(.083,min(.72*gap,gap*(.48*brief+.52*span/gap)))
        if w>=2 and measured:
            articulation='finger'
            gain*=.96
            if w>=3 and len({p%12 for s,p in fingers}&set(m.harm.notes))>=3:
                root,q=m.harm.root,m.harm.quality
        elif w>=3:
            root,q=m.harm.root,m.harm.quality
            up=m.up
            spread=min(.40*gap,span*.53,roll*(1.16 if m.finish else 1.))
            articulation='strum'
            if up:gain*=.83
            if staccato and not m.finish and not m.shaped:
                if intent.role=='groove':
                    # The left hand can keep one accent ringing while
                    # choking the one before a rest. Avoid uniform gates.
                    gate_ratio=ring
                    if m.weight>.67 and (i==0 or out[-1].duration<.30*intent.pulse):
                        gate_ratio=max(gate_ratio,min(.86,.74*intent.feel.gate+.41*m.weight))
                    if gap>1.29*intent.pulse:gate_ratio=min(.37,gate_ratio)
                    span=min(.86*gap,max(.102,gap*gate_ratio))
                else:span=min(span,.59*gap)
        elif w==2:
            articulation='double'
            spread=min(.026,gap*.08)*rng.uniform(.13,.70)
            gain*=.96
        else:
            s,p=fingers[0];fret=p-TUNING[s]
            prev=out[-1] if out else None
            adjacent=prev and len(prev.strings)==1 and prev.strings[0][0]==s
            delta=p-prev.strings[0][1] if adjacent else 0
            link=adjacent and t-prev.t<.62 and .66*(t-prev.t)<prev.duration
            if ornament and span>.31 and (m.finish or i==0) and not any(g.contacts for g in out):
                contacts=expression.cyclic(ornament,s,p,span,intent.key,fret,rng)
                if contacts:articulation=ornament
            elif bends and p>40 and span>.247 and (i==0 or m.finish or not any(g.articulation=='bend' for g in out)):
                fingers,width=expression.suitable_bend(fingers,details[3],details[2],fret)
                if width:
                    articulation='bend'
                    s,p=fingers[0]
                    delta=width
            elif link and abs(delta)>=2 and min(fret,fret-delta)>0 and abs(delta)<=6 and (
                    (slides and not any(g.articulation=='slide' for g in out)) or
                    (span>.23 and not staccato and rng.random()<.19)):
                articulation='slide'
            elif link and 1<=abs(delta)<=3 and (not staccato or gap<.20) and (
                    gap<.19 or ('hammer' if delta>0 else 'pull-off') in names or rng.random()<.34) and not m.finish:
                articulation='hammer' if delta>0 else 'pull-off'
                gain*=.85
            elif 'harmonic' in names and m.finish and p>=52:
                articulation='harmonic'
            elif not m.finish and is_electric and p<55 and (staccato or drive>.41 or 'palm-mute' in names) and (
                    m.weight<.8 or delta==0 or rng.random()<.46):
                articulation='palm-mute'
                span=min(.31,gap*.76,span)
            elif span>.395 and fret>0 and not low and (vibrato or (is_electric and m.finish) or drive>.51):
                articulation='vibrato'
            elif not is_electric and (not intent.strummed or m.weight<.65):
                articulation='finger'
            if adjacent and delta==0 and gap<.178 and not contacts:articulation='tremolo'
            path,colors=expression.paths(articulation,s,p,span,rng,delta,details)
        weights=(1.,)*w
        out.append(Touch(float(t),max(.06,span),fingers,float(np.clip(gain,.38,1.65)),up,
                    float(spread),root,q,articulation,path,dynamics=weights,color_paths=colors,contacts=contacts))
    held=let_ring(out,moves,intent,profile,rng)
    if measured:return hand.express(held,measured,rng)
    return stroke.perform(held,events,intent,rng)

def imagine(events,profile,context=Context(),mode='answer',seed=0,support=False,*,acoustic=None,
            contacts=(),changes=(),clock=None,source=None,launch=None,completed=False):
    if mode not in MODES:raise ValueError('未知的接句方式。')
    intent=understand(events,profile,context,mode,seed,support,acoustic=acoustic)
    if contacts and not support:
        from . import groove,comping,harmonic_plan,handoff
        cycle=groove.infer(contacts,events,intent.feel)
        if cycle and (intent.strummed or cycle.same>.54):
            from . import coordination
            cycle=coordination.periodic_changes(cycle,events,changes)
            if source:
                from . import shift,rakes
                cycle=shift.apply(cycle,*source)
                cycle=rakes.detect(cycle,*source)
            intent=replace(intent,strummed=True,cycle=cycle,
                role='groove' if mode=='answer' else intent.role)
            intent=harmonic_plan.sounded(events,changes,intent)
            from . import pressed
            cycle=replace(cycle,fingering=pressed.hear(contacts,intent))
            if source:
                from . import changeover
                cycle=changeover.observe(cycle,events,intent.harmonic_run,*source)
                from . import righthand
                cycle=replace(cycle,coordination=righthand.analyze(cycle,contacts,intent.pulse,*source))
            if clock is not None:
                now,pacing,manual,trace=clock
                h=handoff.decide(events,intent,now,pacing,manual=manual,heard_until=trace,completed=completed)
                if launch is not None and not manual and pacing!='manual':
                    times=comping.length(events,intent,mode)
                    at,idx=launch.prepare(cycle,times,h.guard,now)
                else:at,idx=cycle.entrance(max(now,h.guard))
                cycle=replace(cycle,entry=idx,due=at)
            else:cycle=replace(cycle,entry=cycle.entrance(events[-1].t+events[-1].duration)[1])
            intent=replace(intent,cycle=cycle)
            result=comping.arrange(events,profile,intent,context,mode,seed)
            if result is not None:
                gestures,info,taps=result
                if not all(playable(g.strings) for g in gestures):raise ValueError('复合弹拨指法越界。')
                return Score(gestures,intent,mode,int(seed),info,taps)
            intent=replace(intent,cycle=None)
        elif intent.strummed:intent=harmonic_plan.sounded(events,changes,intent)
    moves,info=draw(events,intent,context,mode,seed)
    rng=np.random.default_rng([2533,int(seed),context.count])
    gestures=play(moves,events,intent,profile,rng,seed)
    info['expressive_timing']=nuance.MODEL
    info['right_hand']=stroke.MODEL
    if not all(playable(g.strings) for g in gestures):raise ValueError('没有合适的六弦指法。')
    taps=ghost.arrange(gestures,profile.muting,intent,rng)
    info['muted_contacts']=[h.public() for h in taps]
    return Score(gestures,intent,mode,int(seed),info,taps)
