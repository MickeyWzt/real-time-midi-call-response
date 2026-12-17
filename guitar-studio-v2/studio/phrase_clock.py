"""Share a measured beat across the handoff, every attack, and string release.

The composer still chooses pitches, gestures and rests. Each candidate time is
measured from the player's clock, including when the first attack is offbeat.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
import numpy as np
from scipy import ndimage
from . import note_length
from .features import mono,change_rate


def transients(x,sr):
    """Listen for pick noise and muted backbeats independently of the fretting hand."""
    offset=max(0,len(x)-14*sr)
    y=change_rate(mono(x[offset:]),sr,12000)
    if len(y)<14400:return None
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,120),240)[::60]
    # Time-domain subbands, with a shorter window than pitch recognition.
    # Local whitening keeps a loud ringing bass from obscuring a brush.
    def level(v):return np.sqrt(np.mean(v*v,axis=1)+1.e-10)
    bands=np.array([level(frames),level(np.diff(frames,axis=1)),level(np.diff(frames,n=2,axis=1))])
    bands=np.sqrt(bands/np.maximum(1.e-4,ndimage.maximum_filter1d(bands,201,axis=1)))
    attack=np.maximum(0.,bands[:,3:]-bands[:,:-3]).mean(0)
    top=ndimage.maximum_filter1d(attack,13)
    found=np.where((top==attack)&(attack>max(.062,np.percentile(attack,92)*.56)))[0]
    if len(found)<6:return None
    return offset/sr+.005*(found+2),attack[found].astype(float)**1.4


@dataclass(frozen=True)
class Pulse:
    period: float
    origin: float
    cells: tuple
    strength: float
    weight: tuple
    accent: tuple
    label: str
    pattern: tuple = ()
    emphasis: tuple = ()

    def slots(self, at):
        t = np.atleast_1d(at)
        beats = np.floor((t-self.origin)/self.period)
        pos = (np.arange(-1,2)[:,None]+self.cells).ravel()
        return self.origin+self.period*(beats[:,None]+pos)

    def positions(self,t):
        delta=(np.asarray(t)-self.origin)/self.period
        n=len(self.cells)
        return np.rint(n*delta).astype(int)


@dataclass(frozen=True)
class Entrance:
    first: float
    step: float

    def rearm(self, hand, now):
        """A missed launch must not invert a swung long/short pair."""
        earliest = max(now,hand.guard)
        n = max(0,math.ceil((earliest-self.first-.009)/self.step))
        time = max(earliest,self.first+n*self.step)
        return replace(hand,requested=time,reason='phrase-clock')


def repetition(slots,gain,n):
    """Estimate recurring rests and accents only when a cycle predicts another."""
    slots, ix=np.unique(slots,return_index=True)
    first,last=slots[0],slots[-1]
    occupied=set(slots)
    best=.0
    result=(),()
    for length in (2*n,3*n,4*n,6*n,8*n):
        if last-first<1.78*length or len(slots)<7:continue
        pairs=[i for i in slots if i-length>=first]
        if len(pairs)<4:continue
        matched=sum(i-length in occupied for i in pairs)
        rate=(2.*matched)/(len(pairs)+sum(slots+length<=last))
        if rate<.69:continue
        phases=np.arange(length)
        hits=np.bincount(slots%length,minlength=length)
        exposure=np.bincount(np.arange(first,last+1)%length,minlength=length)
        prob=(hits+.38)/(exposure+.76)
        accents=[float(np.median(gain[ix][slots%length==k])/np.median(gain)) if hits[k]>=2 else 1.
                 for k in phases]
        evidence=rate-.004*length+.23*np.std(prob)
        if evidence<=best:continue
        best=evidence
        result=tuple(map(float,prob)),tuple(accents)
    return result


def short_run(t, a, feel):
    """A short, even run establishes spacing but is weak evidence for meter."""
    gaps=np.diff(t)
    index=np.arange(len(t))
    step,origin=np.polyfit(index,t,1)
    n=round(feel.local/step)
    if (n not in (2,3,4) or abs(n*step/feel.local-1.)>.036
            or np.max(abs(gaps/step-1.))>.14 or np.median(abs(gaps/step-1.))>.052
            or np.max(abs(t-origin-index*step))>.095*step):
        return None
    accents=[]
    for i in range(n):
        lane=a[i::n]
        accents.append(float(np.median(lane)/np.median(a)) if len(lane)>=2 else 1.)
    return Pulse(float(step*n),float(origin),tuple(i/n for i in range(n)),
                 min(.82,feel.reliable),(1./n,)*n,tuple(accents),'even-run')


def check_period(pulse,sound):
    """Refine tempo around the center of evidence, keeping phase and rate coupled."""
    if sound is None or pulse.label=='even-run':return pulse
    hits,power=sound
    if hits[-1]-hits[0]<3*pulse.period:return pulse
    center=float(np.average(hits,weights=power))
    b=pulse.period
    periods=b*np.linspace(.975,1.025,51)
    angle=2j*np.pi*(hits-center)[:,None]/periods
    shape=np.array([abs(power@np.exp(angle*j))/power.sum() for j in (1,2,3,4)])
    score=np.array([.86,1.,.6,.65])@(shape**2)
    score-=.05*((periods/b-1.)/.025)**2
    candidate=periods[score.argmax()]
    refined=float(b+.8*(candidate-b))
    return replace(pulse,period=refined,origin=center+(pulse.origin-center)*refined/b)


def estimate(events, feel):
    if len(events)<6 or feel.kind=='unmetered' or feel.reliable<.49 or abs(feel.motion)>.067:
        return None
    g = events[-36:]
    t = np.asarray([v.t for v in g],float)
    if np.any(np.diff(t)<=0.):return None
    a = np.clip([v.gain for v in g],.26,1.8)
    if t[-1]-t[0]<3.*feel.local:
        return short_run(t,a,feel)
    w = np.sqrt(a)*np.exp((t-t[-1])/15.)
    w *= np.clip(np.diff(t,append=t[-1]+g[-1].duration)/.145,.46,1.)
    w /= w.sum()
    period = feel.local*np.linspace(.944,1.056,113)
    x = (t-t[-1])/period[:,None]
    prior = .074*((period/feel.local-1.)/.048)**2
    best = None
    # Select between a binary pulse, long/short pairs, triplets and a
    # sixteenth-note grid. Denser grids need stronger evidence.
    options=[('duple',2,.5,0.),('triplet',3,.5,.102),('sixteenth',4,.5,.174)]
    if feel.swing>.54:
        options.append(('swing',2,feel.swing,-.07))
    for name,n,off,penalty in options:
        ph = np.angle(np.exp((2j*np.pi*n)*x)@w)/(2*np.pi*n)
        for flip in (range(2) if off!=.5 else range(1)):
            shift = ph + flip*.5 - .5*(off-.5)
            # Two robust refinements. Quiet ornaments can lie off the grid.
            for _ in range(2):
                delta=x-shift[:,None]
                k=np.rint(delta*n)
                target=k/n+(k%2)*(off-.5)
                remainder=delta-target
                trust=w/(1.+(remainder/.085)**2)
                shift=shift+(trust*remainder).sum(1)/trust.sum(1)
            delta=x-shift[:,None]
            k=np.rint(delta*n)
            rem=delta-(k/n+(k%2)*(off-.5))
            width=np.clip(.024/period+.022,.052,.095)
            agreement=1./(1.+(rem/width[:,None])**2)
            merit=agreement@w-penalty-prior
            j=int(merit.argmax())
            if best is None or merit[j]>best[0]:
                best=(merit[j],name,n,off,period[j],shift[j],rem[j],k[j].astype(int),width[j])
    merit,name,n,off,b,phi,err,slot,width=best
    inlier=np.abs(err)<min(.132,1.58*width)
    if (merit<.305 or inlier.sum()<max(5,.55*len(t)) or inlier[-4:].sum()<2 or
            np.unique(slot[inlier]).size<5):return None
    # A newly established tempo has priority over an older persistent beat.
    tail=np.diff(t)[-4:]
    if np.std(tail)/tail.mean()<.056 and np.median(abs(tail/b*n-np.rint(tail/b*n)))>.15:
        return None
    strength=float(np.clip((merit-.21)*1.8,.26,.988)*min(1.,(len(g)-2)/7.))
    if name in ('sixteenth','triplet'):
        # A fine grid can fit a short rubato solo by chance. Look for the
        # same subdivision in both halves and leave uncertain passages alone.
        drift=abs(b/feel.local-1.)
        if len(t)<12 and (drift>.019 or feel.reliable<.86):return None
        if drift>.028 and merit<.5:return None
        if any(np.mean(piece)<.49 for piece in np.array_split(inlier,2)):return None
        strength*=.87
    origin=float(t[-1]+b*phi)
    cells=[]; weights=[]; accents=[]
    for i in range(n):
        mask=(slot%n==i)&inlier
        support=w[mask].sum()
        delay=0.
        if mask.sum()>=3:
            delay=np.clip(np.average(err[mask],weights=w[mask]),-.042,.042)
        cells.append(float(i/n+(i%2)*(off-.5)+delay*.62))
        weights.append(float(support))
        accents.append(float(np.median(a[mask])/np.median(a)) if mask.sum()>=3 else 1.)
    pattern,emphasis=repetition(slot[inlier],a[inlier],n)
    return Pulse(float(b),origin,tuple(cells),strength,tuple(weights),tuple(accents),name,
                 pattern,emphasis)


def entrance(pulse, hand, elapsed, lead, cycle):
    if cycle:return hand,None
    earliest=max(elapsed,hand.guard)
    slots=pulse.slots(hand.requested+lead)[0]-lead
    score=abs(slots-hand.requested)
    strength=np.tile(pulse.weight,3)
    score+=pulse.period*.106*(strength.max()-strength)
    if pulse.pattern:
        index=pulse.positions(slots+lead)%len(pulse.pattern)
        score+=pulse.period*.41*(max(pulse.pattern)-np.asarray(pulse.pattern)[index])
    score[slots<earliest-.013]=np.inf
    pick=int(score.argmin())
    if not np.isfinite(score[pick]):return hand,None
    proposed=max(earliest,float(slots[pick]))
    if abs(proposed-hand.requested)>min(.236,.55*pulse.period):return hand,None
    take=hand.requested+(proposed-hand.requested)*min(1.,.54+pulse.strength)
    if abs(take-hand.requested)<.006:take=hand.requested
    # Preserve a pickup even if the driver misses the first feasible entry.
    step=pulse.period
    if pulse.label in ('duple','even-run') and np.ptp(pulse.accent)<.16:
        if pulse.label=='even-run' or min(pulse.weight)>.3:
            step/=len(pulse.cells)
    lock=Entrance(take,step)
    return replace(hand,requested=take,reason='phrase-clock'),lock


def sequence(pulse, original, first, feel, cycle=None):
    """Jointly select a monotone path. Penalize disturbing short runs or rests."""
    b=pulse.period
    source=original-original[0]
    amount=pulse.strength
    if cycle:
        pulses=round(cycle.period/b)
        if pulses<1 or abs(cycle.period/b-pulses)>.17:return original.copy()
        ratio=pulses*b/cycle.period
        amount*=.54
    else:ratio=b/feel.local
    baseline=first+source*(1.+np.clip(ratio-1.,-.047,.047)*min(1.,1.5*amount))
    grid=pulse.slots(baseline)
    distance=grid-baseline[:,None]
    # The unmodified timing is always an option, especially for ornaments.
    locations=np.column_stack((baseline,grid))
    penalties=np.minimum(4.,(np.min(abs(distance),1)/(.12*b))**2+.38)
    cost=(distance/(b*.31))**2+.32*(max(pulse.weight)-np.tile(pulse.weight,3))
    if pulse.pattern and not cycle:
        slots=pulse.positions(grid)%len(pulse.pattern)
        cost+=1.64*(max(pulse.pattern)-np.asarray(pulse.pattern)[slots])
    cost[abs(distance)>min(.184,b*.43)]=np.inf
    cost=np.column_stack((penalties,cost))
    value=np.full(cost.shape[1],np.inf);value[0]=0.
    parent=np.zeros(cost.shape,dtype=int)
    typical=np.asarray(feel.units[-28:])
    for i in range(1,len(original)):
        gap=locations[i,:,None]-locations[i-1,None,:]
        target=baseline[i]-baseline[i-1]
        ratio=gap/target
        change=(np.log(np.maximum(.1,ratio))/.48)**2
        if len(typical):
            # Reinforce intervals heard repeatedly, without copying their order.
            affinity=np.exp(-.5*((gap[...,None]/b-typical)/.092)**2).mean(-1)
            change-=.76*affinity
        change[(gap<.072)|(ratio<.54)|(ratio>1.88)]=np.inf
        options=change+value
        parent[i]=options.argmin(1)
        value=cost[i]+options.min(1)
    if not np.isfinite(value).any():return original.copy()
    path=np.empty(len(original),dtype=int)
    path[-1]=value.argmin()
    for i in range(len(original)-1,0,-1):path[i-1]=parent[i,path[i]]
    times=locations[np.arange(len(path)),path]
    # Retain part of the hand model's timing, including small early/late notes.
    blend=min(.887,amount*1.19)
    if cycle:blend*=.56
    y=baseline+(times-baseline)*blend
    return original[0]+y-y[0]


def choose(score,events,pulse,hand,elapsed,sound=None):
    """Listen for the same beat and accents over two horizons before committing.

    A low grid error alone can still invert a syncopation or erase swing.
    Compare weighted beat harmonics of the call and the proposed reply.
    The reference ends at the player's last attack, with no lookahead.
    """
    notes=score.gestures
    intent=score.intent
    old=np.array([g.t for g in notes])
    aligned,lock=entrance(pulse,hand,elapsed,old[0],intent.cycle)
    timed=sequence(pulse,old,aligned.requested+old[0],intent.feel,intent.cycle)
    heard=events[-36:]
    b=pulse.period
    # Compare both the robust fit and the local tempo heard by the audio
    # estimator. Their disagreement increases uncertainty in the second half.
    rates=np.array([b,intent.feel.local])
    freq=(2j*np.pi*np.arange(1,5)[None,:]/rates[:,None]).ravel()
    parts=np.outer([.75,.25],[.79,1.,.55,.54]).ravel()
    def energy(seq):
        return np.array([np.clip(g.gain,.47,1.6)**.72*(1.17 if g.multi else 1.) for g in seq])
    def focus(x,w):
        return np.exp(x[:,None]*freq).T@(w/w.sum())
    t=np.asarray([g.t for g in heard])
    reference=focus(t,energy(heard)*np.exp((t-t[-1])/18.))
    if sound is not None:
        hits,power=sound
        mask=(hits>=t[0]-.06)&(hits<=t[-1]+.12)
        if mask.sum()>=6:
            picked=focus(hits[mask],power[mask]*np.exp((hits[mask]-t[-1])/18.))
            reference=.47*reference+.53*picked
    mass=energy(notes)
    # Relative emphasis on individual beat positions, not just mean tempo.
    planned=old+hand.requested
    proposal=timed+aligned.requested
    first_only=old+aligned.requested
    best=np.inf
    selected=planned
    candidates=[planned,proposal,.5*(planned+proposal),first_only]
    if not intent.cycle:
        # A small common bias in the proposed spacing can accumulate into
        # an extra stroke or a missed one. Count intervals from the first
        # contact in a regular run, retaining its individual deviations.
        unit=np.median(np.diff(t))
        steps=np.diff(old)/unit
        if (len(steps)>=5 and np.max(abs(np.diff(t)/unit-1.))<.14
                and np.max(abs(steps-np.rint(steps)))<.24 and min(steps)>.74):
            slots=np.r_[0.,np.cumsum(np.rint(steps))]
            spacing=(t[-1]-t[0])/(len(t)-1)
            residual=old-old[0]-slots*np.polyfit(slots,old,1)[0]
            candidates.append(first_only[0]+slots*spacing+.42*np.clip(residual,-.1*unit,.1*unit))
        # A pickup and a downbeat do not have interchangeable accents.
        # Allow neighbouring starts, but do not add a full beat of delay.
        alts=pulse.slots(hand.requested+old[0])[0]-old[0]
        for onset in alts:
            if onset<max(hand.guard,elapsed) or abs(onset-hand.requested)>min(.227,.56*b):continue
            if abs(onset-aligned.requested)<.016:continue
            alt=sequence(pulse,old,onset+old[0],intent.feel,None)
            candidates.append(alt+onset)
    initial=np.diff(old)
    ratios=np.clip(np.diff(t)/b,.1,4.)
    # Keep both the short passing notes and the longer breath of a phrase.
    quantiles=np.array([.18,.46,.76,.9])
    source=np.quantile(np.log(ratios),quantiles)
    # A strum starts a little before its audible accent. Allow the whole
    # phrase to sit just ahead of or behind a subdivision, without changing
    # the spacing of the notes or clipping the player's final chord.
    move=np.zeros(1)
    if sound is not None and not intent.cycle:
        move=np.arange(-10,11)*min(.011,b*.024)*pulse.strength
    rotation=np.exp(move[:,None]*freq)
    for trial in candidates:
        gaps=np.diff(trial)
        if np.any(gaps<.071):continue
        later=trial>=(trial[0]+trial[-1])*.5
        whole=abs(rotation*focus(trial,mass)-reference)
        end=abs(rotation*focus(trial[later],mass[later])-reference)
        mismatch=(.53*whole+.47*end)@parts
        density=abs(np.quantile(np.log(gaps/b),quantiles)-source).mean()
        loss=mismatch+.65*density+.29*np.mean(abs(np.log(gaps/initial)))
        delta=trial[0]+move-planned[0]
        loss+=(.22*abs(delta)+.48*abs(move))/b
        loss[(trial[0]+move-old[0]<max(hand.guard,elapsed)-1.e-8)|
             (abs(delta)>min(.236,.56*b))]=np.inf
        k=int(loss.argmin())
        if loss[k]<best:
            best=loss[k]
            selected=trial+move[k]
    due=float(selected[0]-old[0])
    if lock is not None:
        lock=replace(lock,first=due)
    result=replace(aligned,requested=due)
    return selected-due,result,lock


def project(score, events, pulse, entry, times=None):
    original=score.gestures
    starts=np.array([g.t for g in original],float)
    cycle=score.intent.cycle
    new=sequence(pulse,starts,entry+starts[0],score.intent.feel,cycle) if times is None else times
    if np.any(np.diff(new)<.071):new=starts.copy()
    before=np.diff(starts); after=np.diff(new)
    held=note_length.forecast(events,original,new,pulse.period)
    if held is not None:held=note_length.redistribute(events,original,starts,held)
    def warp(time):
        if time>=starts[-1]:return new[-1]+time-starts[-1]
        return float(np.interp(time,starts,new))
    def scale_path(paths,scale):
        return tuple((s,tuple((t*scale,*data) for t,*data in pts)) for s,pts in paths)
    output=[]
    for i,g in enumerate(original):
        if i==len(original)-1:
            output.append(replace(g,t=float(new[i])))
            continue
        old=before[i]; new_gap=after[i]
        base=float(g.duration)
        # Keep rests, do not turn a gap into a held note. Sustain on another
        # string can extend past one or more of the following attacks.
        duration=warp(g.t+base)-new[i]
        protected=(g.articulation in ('palm-mute','staccato','dead','snap','trill','tremolo') or
                   g.contacts or original[i+1].articulation in ('hammer','pull-off','slide'))
        shift=0.
        if held is not None and not protected and .28<=base/old<1.075:
            alpha=pulse.strength*(.49 if cycle else .82)
            predicted=float(held[i])*new_gap
            shift=float(np.clip((predicted-duration)*alpha,-min(.12,.16*new_gap),min(.12,.20*new_gap)))
            if base/old>=.9:shift=max(shift,-.092*new_gap)
        span=max(.056,duration+shift)
        scale=span/max(.025,base)
        holds=tuple(float(max(.045,warp(g.t+d)-new[i]+(shift if .28*old<d<1.075*old else 0.)))
                    for d in g.string_hold)
        # Preserve the actual sweep shape inside each chord.
        width=max((*g.offsets,g.spread))
        inside=min(1.,.65*min(span,new_gap)/max(.001,width))
        offsets=tuple(x*inside for x in g.offsets)
        if offsets and holds:holds=tuple(max(t+.023,h) for t,h in zip(offsets,holds))
        lift=g.fret_lift
        if lift:lift=(lift[0],lift[1]*new_gap/old,*lift[2:])
        accent=1.
        if not cycle and not protected:
            ix=int(np.argmin(abs(pulse.slots(entry+new[i])[0]-entry-new[i])))%len(pulse.cells)
            target=pulse.accent[ix]
            if pulse.emphasis:
                cell=int(pulse.positions(entry+new[i]))%len(pulse.pattern)
                target=.27*target+.73*pulse.emphasis[cell]
            accent+=float(np.clip(target-1.,-.27,.27))*.55*pulse.strength
        output.append(replace(g,t=float(new[i]),duration=float(span),gain=float(g.gain*accent),
                              string_hold=holds,offsets=offsets,spread=g.spread*inside,fret_lift=lift,
                              pitch_paths=scale_path(g.pitch_paths,scale),
                              color_paths=scale_path(g.color_paths,scale),
                              contacts=tuple((t*scale,*other) for t,*other in g.contacts)))
    taps=tuple(replace(t,at=warp(t.at), size=max(.024,warp(t.at+t.size)-warp(t.at))) for t in score.ghosts)
    return output,taps


def on_cycle(pulse,cycle):
    """Follow the measured return of a repeating hand, including syncopation.

    A second rate estimate can be right within 1% and still move the last
    stroke noticeably. Keep the cycle clock for the repeated downstrokes.
    The phase origin is near the player's last attack.
    """
    if cycle is None or cycle.confidence<.68:return pulse
    n=round(cycle.period/pulse.period)
    if n<1 or abs(cycle.period/pulse.period-n)>.17:return pulse
    return replace(pulse,period=float(cycle.period/n))


def arrange(score, events, hand, elapsed, source=None,*,respect_cycle=False):
    intent=score.intent
    if hand.style=='manual' or intent.support or len(score.gestures)<3:
        return score,hand
    pulse=estimate(events,intent.feel)
    if pulse is None:return score,hand
    sound=transients(*source) if source is not None else None
    initial=pulse.period
    pulse=check_period(pulse,sound)
    measured=pulse.period
    # Experimental only. The matched playback check found that duration
    # drift decreased but late accent placement worsened on average.
    if respect_cycle:pulse=on_cycle(pulse,intent.cycle)
    times,placed,lock=choose(score,events,pulse,hand,elapsed,sound)
    notes,taps=project(score,events,pulse,placed.requested,times)
    trace=dict(subdivision=pulse.label,seconds=pulse.period,strength=pulse.strength,
               entry_before=hand.requested,entry_after=placed.requested,prior=hand.reason,
               phase_weights=pulse.weight,cycle_slots=len(pulse.pattern),initial_period=initial,
               audio_contacts=len(sound[0]) if sound is not None else 0,
               measured_period=measured,cycle_anchored=abs(pulse.period-measured)>1.e-8,
               gate_model=note_length.MODEL.stem if note_length.load() else None)
    search=dict(score.search,phrase_clock=trace,muted_contacts=[t.public() for t in taps])
    return replace(score,intent=replace(intent,entrance=lock),gestures=notes,ghosts=taps,search=search),placed
