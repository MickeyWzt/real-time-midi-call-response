"""Joint choice of a sequence of pitched and damped contacts.

Stable accents are protected, while less certain in-between motions are
inferred in context. The score remains in seconds. The latent clock is
used to compare neighbouring positions only.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from functools import lru_cache
import numpy as np
from scipy.special import log_softmax,softmax
from . import gesture_field as f,response_motion
from .features import spectrum,mono
from .groove import Place

@dataclass(frozen=True)
class Layout:
    step:float
    phase:float
    history:tuple
    known:tuple
    periods:int
    confidence:float
    signature:tuple=()
    def location(self,offset):return int(np.rint((offset-self.phase)/self.step))%16

def locate(c,pulse):
    period=c.period
    step=period/16
    if not .084<step<.302 or pulse<=0:return None
    ratio=period/(pulse*4.)
    mult=min((1.,2.),key=lambda q:abs(q-ratio))
    if abs(ratio/mult-1.)>.142:return None
    # Fit phase to measured contacts. Do not push an elastic performance
    # onto an equal grid when it does not support one.
    offsets=np.array([q.offset for q in c.places])
    gain=np.array([q.certainty*(.24+.76*min(q.gain,1.15)) for q in c.places])
    v=np.average(np.exp(2j*np.pi*offsets/step),weights=gain)
    if abs(v)<.44:return None
    center=float(np.angle(v)*step/(2.*np.pi))
    idx=np.rint((offsets-center)/step).astype(int)
    sounding=[p%16 for p,q in zip(idx,c.places) if q.voice!='brush']
    if len(set(sounding))<len(sounding):return None
    return step,center,int(mult),float(abs(v))

def analyze(c,points,pulse,audio,sr):
    if not c.fingering or not c.fingering.active:return None
    frame=locate(c,pulse)
    if not frame:return None
    step,phase,width,conf=frame
    stop=len(audio)/sr
    offset=max(0.,stop-4.*c.period-.68)
    y=spectrum(mono(audio[round(sr*offset):]),sr)
    v=sorted((p for p in points if p.t>=offset and p.t<stop-.017),key=lambda p:p.t)
    if len(v)<4:return None
    t=np.array([p.t for p in v])
    extra=f.transient(y,t-offset)
    at=np.r_[t,np.asarray(extra)+offset]
    row=f.measure(y,at-offset)
    weak=[i for i,p in enumerate(v) if p.muted]
    weak+=list(range(len(v),len(row)))
    row[weak,2]=1.
    row[weak,5:]*=.11
    line=c.origin+phase
    boundary=line+np.floor((stop-line+.25*step)/c.period)*c.period
    if boundary<stop-.5*step:boundary+=c.period
    start=boundary-f.HISTORY*c.period
    source,_=f.grid(at,row,start,step,16*f.HISTORY)
    times=start+np.arange(len(source))*step
    known=(times>=max(offset,t.min()-.52*step))&(times<stop-.01)
    source*=known[:,None]
    a=source.reshape(f.HISTORY,16,-1)
    if a[:,:,0].sum()<5:return None
    from . import hand_range
    return Layout(step,phase,tuple(tuple(tuple(map(float,v)) for v in bar) for bar in a),
            tuple(tuple(map(bool,v)) for v in known.reshape(-1,16)),width,conf,
            hand_range.forecast(y,v,offset))

def states(layout,c,spec):
    step=layout.step
    u=np.asarray(layout.history,'f')
    known=np.asarray(layout.known,'f')
    change=np.zeros(16,'f')
    for g in spec[1:]:
        if g.entry:change[layout.location(g.place.offset)]=1.
    x=f.encode(u,known,np.full(16,.5*layout.periods),change,step)
    z,a=f.predict(x)
    logits,attr,trans=f.predict(x,f.load(f.CHAIN))
    # A regular pulse keeps a direct imprint of the source. A second
    # head models dependence on the immediately preceding physical act.
    joint=.54*(logits[:,None,:]+trans)+.46*z[:,None,:]
    raw=softmax(.46*z+.54*logits,axis=1)
    return u,known,raw,log_softmax(joint,axis=-1),.46*a+.54*attr,response_motion.model(x)

def explain(layout,c,spec):
    u,known,raw,table,attr,_=states(layout,c,spec)
    v=np.sum(u[:,:,0],axis=0)
    present=v/np.maximum(1.,known.sum(0))
    message=[]
    for i,q in enumerate(raw):
        choice=int(q.argmax())
        row=attr[i,choice]
        message.append(dict(slot=i,heard=round(float(present[i]),3),
             distribution=[round(float(z),3) for z in q],strength=round(float(row[2]),2),
             gate=round(float(row[1]),2),width=round(float(row[0])*4.,3)))
    return message

@dataclass(frozen=True)
class Motion:
    kind:int
    width:float
    power:tuple
    low:float
    top:float
    intensity:float
    dropped:bool=False

@dataclass(frozen=True)
class Moment:
    t:float
    slot:int
    step:object
    tap:object
    locked:bool
    cycle:int

def candidate_times(c,layout,spec,taps):
    lead=c.places[c.entry].offset
    step=layout.step
    first=layout.location(lead)
    work={}
    for j,v in enumerate(spec):
        pos=layout.location(v.place.offset)
        n=int(np.rint((v.time-(pos-first)*step)/c.period))*16+pos
        if n in work:return ()
        lock=v.entry or j in (0,len(spec)-1) or v.place.slide
        work[n]=Moment(v.time,pos,v,None,bool(lock),(n-first)//16)
    if not work:return ()
    start=min(work);end=max(work)
    for t,k,p in taps:
        pos=layout.location(p.offset)
        n=int(np.rint((t-(pos-first)*step)/c.period))*16+pos
        if n in work or n<=start or n>=end:continue
        work[n]=Moment(t,pos,None,(t,k,p),False,(n-first)//16)
    entries=[]
    for n in range(start,end+1):
        if n in work:entries.append(work[n]);continue
        pos=n%16
        near=(n-first)*step
        t=near+np.clip(layout.phase+first*step-lead,-.22*step,.22*step)
        entries.append(Moment(t,pos,None,None,False,(n-first)//16))
    if min(np.diff([z.t for z in entries]),default=0.)<.039:return ()
    return tuple(entries)

def likelihood(c,layout,memory,known,raw,joint,attrs,entries):
    n=len(entries)
    kinds=np.arange(f.GROUPS)
    values=np.stack([joint[q.slot] for q in entries])
    target=np.array([x.step is not None for x in entries])
    fire=np.zeros(n)
    measured=memory[:,:,0]*known
    z=memory[...,1][(measured>.5)&(memory[:,:,2]<.5)]
    reference=float(np.median(z)) if len(z) else -.32
    for j,d in enumerate(entries):
        i=d.slot
        edge=np.zeros(f.GROUPS)
        q=d.step
        support=measured[:,i].sum()/max(1.,known[:,i].sum())
        carried=raw[i,f.LOW:].sum()
        if q:
            p=q.place
            fire[j]=float(np.clip(.52*carried+.48*p.certainty,.48,.995))
            if p.voice=='low':
                edge[f.LOW]+=.79
                if c.thumb and p.repeats>1:
                    edge[f.LOW]+=1.23
                    if (p.attack and max(p.attack[:3])>.72 and
                        j+1<n and entries[j+1].step and entries[j+1].step.place.voice=='high'):
                        edge[:f.LOW]=-1.e4;edge[f.LOW+1:]=-1.e4
                edge[f.TREBLE]-=1.24
            elif p.voice=='high':
                edge[f.HIGH]+=.40;edge[f.TREBLE]+=.58
                edge[f.LOW]-=1.95
            elif p.voice=='both':
                light=p.gain<.81 and p.width<.67
                edge[f.BOTH]+=.18 if light else .51
                edge[f.TREBLE]+=.15
                if c.thumb and p.attack:
                    lower=sum(p.attack[:2])
                    if lower>.25:
                        edge[f.BOTH]+=1.48*min(1.,lower/.42)
                        edge[f.TREBLE]-=.76
                    elif lower<.065:edge[f.TREBLE]+=.73
                if not light:
                    edge[f.LOW]-=.64;edge[f.HIGH]-=.36
            edge[f.REST]-=1.26*p.certainty
            edge[f.DRY]-=.76*p.certainty
            if d.locked:
                fire[j]=1.
                edge[:2]=-1.e4
                if p.voice=='both' and j>0:edge[f.BOTH]+=.53
                if p.slide:edge[:f.BOTH]=-1.e4
                if j+1==n:edge[:f.TREBLE]=-1.e4
        elif d.tap:
            fire[j]=min(.48,carried*.57)
            edge[f.DRY]+=.84+.36*support
            edge[f.BOTH]-=1.41
            if d.tap[-1].gain<.19:edge[f.LOW:]-=.51
            # A measured run of alternating muted returns is one
            # continuous movement of the picking hand. Losing two in
            # sequence here creates an unintended hole in the groove.
            if d.tap[-1].repeats>=2 and d.tap[-1].certainty>=.69:
                linked=(j>0 and entries[j-1].tap or j+1<n and entries[j+1].tap)
                if linked:
                    edge[f.REST]-=1.35
                    edge[f.DRY]+=.81
        else:
            # A previously empty phase may become a real answer, but not
            # an arbitrary extra sweep across a held chord.
            fire[j]=min(.42,carried*.69)*(.46+.54*support)
            edge[f.DRY]-=.47
            edge[f.BOTH]-=1.51
            edge[f.TREBLE]-=.56
            if support<.1:edge[f.DRY:]-=1.75
            if c.thumb and support<.26:edge[f.DRY:]-=1.82
            if j and entries[j-1].step and entries[j-1].step.place.slide:edge[f.DRY:]=-1.e4
        if j and entries[j].t-entries[j-1].t<.083:
            if not q:edge[1:]=-1.e4
            elif not entries[j-1].step:values[j-1,:,1:]=-1.e4
        values[j]+=edge[None,:]
    return log_softmax(values,axis=2),fire,reference

def draw(layout,c,entries,latent,seed,turn):
    """Rank whole candidate trajectories, not unrelated random notes."""
    history,known,raw,joint,attrs,whole=latent
    likelihoods,aim,ref=likelihood(c,layout,history,known,raw,joint,attrs,entries)
    rng=np.random.default_rng([int(seed),int(turn),91754])
    pool=156;n=len(entries)
    choice=np.zeros((pool,n),'i')
    score=np.zeros(pool)
    last=np.zeros(pool,dtype='i')
    scheduled=np.array([q.step is not None for q in entries])
    muted=np.array([bool(q.tap) for q in entries])
    prior,style,expression=whole
    offset=np.array([e.slot for e in entries])
    groups=np.cumsum(np.r_[False,offset[1:]<offset[:-1]]).astype(int)
    posterior=np.tile(prior,(groups[-1]+1,1))
    for j,entry in enumerate(entries):
        if entry.locked:
            # Condition the whole movement on protected downbeats,
            # before drawing any weaker subdivision within it.
            mix=np.exp(style[entry.slot,:,f.LOW:]).sum(-1)
            posterior[groups[j]]+=.83*np.log(mix.clip(.000001))
    draws=posterior[:,None,:]+rng.gumbel(size=(len(posterior),pool,len(prior)))
    roles=np.argmax(draws,-1)
    normal=np.arange(pool)
    information=np.zeros(pool)
    unconditioned=np.log(np.maximum(.00001,np.einsum('i,kia->ka',np.exp(prior),np.exp(style))))
    local=np.zeros((pool,n,3),'f')
    # Draw complete Markov paths. Include the greedy path for very
    # regular players. The seed never controls onset phase or tuning.
    for k in range(n):
        state=roles[groups[k]]
        ix=offset[k]
        # The residual relative to the event marginal carries the
        # dependence between strokes without counting a beat twice.
        delta=style[ix,state]-unconditioned[ix]
        p=log_softmax(likelihoods[k,last]+.78*delta.clip(-3.4,3.4),axis=-1)
        noise=rng.gumbel(size=p.shape)*np.linspace(.43,1.18,pool)[:,None]
        last=(p+noise).argmax(1)
        choice[:,k]=last
        score+=p[normal,last]
        information-=(np.exp(p)*p).sum(1)
        local[:,k]=expression[ix,state,last]
    pitched=choice>=f.LOW
    activity=choice!=f.REST
    # The maximum-likelihood *sequence* is often a degenerate loop.
    # Prefer whole performances near the model's expected surprise
    # while ruling out arbitrary low-probability flourishes.
    score=(.19*score-.84*abs(score+.86*information))/max(1,n)**.51
    score-=.53*abs(pitched.sum(1)-aim.sum())
    score-=.35*abs(activity.sum(1)-(scheduled.sum()+muted.sum()*.79))
    score-=.56*np.maximum(.0,(scheduled&(~pitched)).sum(1)-.18*scheduled.sum())
    consecutive=(muted[1:]&muted[:-1])
    for k in np.flatnonzero(consecutive):
        if min(entries[k].tap[-1].repeats,entries[k+1].tap[-1].repeats)<2:continue
        score-=3.1*((~activity[:,k])&(~activity[:,k+1]))
        score-=.55*((choice[:,k]!=f.DRY)&(choice[:,k+1]!=f.DRY))
    for length in [5,8,13]:
        if n<=length:continue
        def silent(a):
            return ~np.lib.stride_tricks.sliding_window_view(a,length,axis=-1).any(-1)
        score-=np.maximum(0,silent(activity).sum(1)-silent(scheduled|muted).sum())*.63
    # A recurring accent is part of a groove. Repeating *all* contact
    # types on weak and strong positions removes its internal melody.
    if n>=24:
        change=(choice[:,16:]!=choice[:,:-16]).sum(1)
        room=1.-np.mean(np.max(raw,1))
        score-=.89*np.maximum(.0,room*(n-16)*.48-change)
        score-=.27*np.maximum(.0,change-(n-16)*.49)
        switch=(pitched[:,16:]!=pitched[:,:-16]).sum(1)
        score-=.52*((switch==0)&(change<3))
        # A thinner excursion can free one lead string. Reward pressure
        # relief within an otherwise dense set of chord attacks.
        if not c.thumb:
            exposed=np.sum((choice==f.HIGH)&scheduled,axis=1)
            score+=.52*(exposed>=1)-.36*np.maximum(.0,exposed-3.)
    if not c.thumb:
        score-=.71*np.maximum(0,np.sum(choice==f.LOW,1)-1.)
    chosen=int(np.argmax(score))
    return choice[chosen],ref,float(score[chosen]),local[chosen],roles[:,chosen].tolist()

def breathe(spec,muted,slots,intent,seed):
    c=intent.cycle
    layout=c.coordination
    keep=(spec,muted,slots,None)
    if not layout or len(spec)<6:return keep
    entries=candidate_times(c,layout,spec,muted)
    if not entries:return keep
    latent=states(layout,c,spec)
    seq,ref,score,pressure,intentions=draw(layout,c,entries,latent,seed,intent.turn)
    history,known,prior,conditional,controls,_=latent
    cluster=[];contacts=[];bound=[]
    lead=c.places[c.entry].offset
    step=layout.step
    # Use actual overlap of the old strokes to decide how much acoustic
    # pressure to give a new offbeat and how quickly it can be released.
    for j,(entry,kind) in enumerate(zip(entries,seq)):
        if kind==f.REST:continue
        pred=controls[entry.slot,kind].copy()
        if kind>=f.LOW:
            pred[:3]=.51*pred[:3]+.49*pressure[j]
        physical=entry.step
        q=physical or min(spec,key=lambda s:abs(s.time-entry.t))
        slot=q.phase
        time=entry.t
        act=entry.slot
        onset=layout.phase+act*step-lead
        onset+=round((time-onset)/c.period)*c.period
        expected=onset+np.clip(pred[-1],-.18,.18)*step
        if not entry.locked:
            trust=.52 if physical and physical.place.variation>.023 else .19 if physical else .36
            time+=float(np.clip((expected-time)*trust,-.019,.019))
        if kind==f.DRY:
            if entry.tap:
                _,i,p=entry.tap
            else:
                i=len(c.places)+act
                p=replace(q.place,voice='brush',gain=.218,high=.091,low=.084,dull=.28,rub=(),
                    slide=0,arrival=0.,offset=layout.phase+act*step,connected=0.,strokes=())
            power=p.gain**.72*np.clip(np.exp((pred[2]-ref)*1.10)*.50,.085,.32)**.28
            contacts.append((float(time),i,replace(p,gain=float(power))))
            continue
        anchored=bool(physical and physical.entry)
        if anchored:bound.append(len(cluster))
        observed=history[:,act][history[:,act,0]>.5]
        depth=float(np.clip(pred[1],.19,1.))
        amp=float(np.clip(np.exp((pred[2]-ref)*1.07),.18,1.63))
        typical=float(np.clip(np.exp((observed[:,1].mean()-ref)*.83),.23,1.58)) if len(observed) else amp
        role='low' if kind==f.LOW else 'high' if kind in (f.HIGH,f.TREBLE) else 'both'
        p=q.place
        if not physical:
            p=replace(p,offset=layout.phase+act*step,slide=0,arrival=.0,connected=.0,strokes=(),
                   repeats=1,attack=(),gain=.59,high=.84*step,low=.9*step,certainty=.47)
        if p.slide:role='both'
        # A breath before a change is quieter than an answer on the new
        # hand, and a dry grace contact has less mass than a pitched one.
        floating=not physical
        after=entries[j+1] if j+1<len(entries) else None
        before_change=bool(after and after.step and after.step.entry)
        drive=1.
        if not anchored and j:
            # Pressure follows the preceding stroke and the upcoming
            # one. The same middle stroke therefore need not have the
            # same intensity in two different continuations.
            count=int(np.sum(seq[max(j-2,0):j]>=f.LOW))
            run=int(np.sum(seq[j+1:j+3]>=f.LOW))
            lean=.054*(run-count)
            if before_change:lean-=.122
            if j>=16 and kind==seq[j-16]:
                other=int(np.sum(seq[max(j-18,0):j-16]>=f.LOW))
                lean-=.091*np.clip(count-other,-1,1)
            drive=float(np.exp(lean))
        if floating:drive*=.72 if entry.tap else .64
        if kind in (f.HIGH,f.LOW) and not c.thumb:drive*=.74
        if kind==f.TREBLE and c.thumb:drive*=.93
        gain=np.clip((p.gain**.41*typical**.27*amp**.32)*drive,.24,1.48)
        powers=np.maximum(.0,pred[4:10])**2
        if p.attack:
            former=np.array(p.attack)
            powers=.49*powers+.51*former
        if powers.sum()<.01:powers=np.ones(6)
        powers/=powers.sum()
        width=float(np.clip(4.*pred[0],1.,5.6))
        up=float(np.clip(p.up*.76+.24*(.5+.5*pred[3]),.0,1.))
        plan=Motion(int(kind),width,tuple(map(float,powers)),float(pred[11]),float(pred[13]),
                    float(gain),floating)
        p=replace(p,gain=float(gain),up=up,voice=role,attack=plan.power)
        cluster.append((q,time,p,len(bound)-1,slot,anchored,depth,plan))
    if len(bound)!=len(slots) or len(cluster)<4 or cluster[0][3]<0:return keep
    if min(np.diff([q[1] for q in cluster]),default=1.)<.079:return keep
    final=[]
    for j,(q,t,p,group,slot,anchor,depth,plan) in enumerate(cluster):
        last=j+1==len(cluster)
        span=cluster[j+1][1]-t if not last else q.duration
        gap=min([u-t for u,k,w in contacts if u>t]+[span])
        if not last and not p.slide:
            weak=plan.dropped
            size=min(.69,gap if gap>.13 else span)
            natural=.91*size*depth
            force=.39 if not weak else .74
            if p.connected>.72 and depth>.63:force*=.42
            low=(1.-force)*p.low+force*natural
            high=(1.-force)*p.high+force*natural
            p=replace(p,low=float(max(.061,low)),high=float(max(.061,high)))
        final.append(replace(q,time=float(t),place=p,group=group,phase=slot,entry=anchor,
               duration=float(span),following=float(gap),motion=plan))
    report=dict(model=f.CHAIN,phase_s=round(layout.phase,4),strength=round(layout.confidence,3),
          step_s=round(step,5),original=len(spec),sounded=len(final),muted=len(contacts),score=round(score,3),
          actions=[int(q) for q in seq],expression=response_motion.MODEL,states=intentions)
    return tuple(final),tuple(contacts),tuple(bound),report

def reach(grip,step,h,thumb,closing):
    m=step.motion
    a=m.kind
    if a==f.LOW:
        bass=[(s,p) for s,p in grip if p%12==h.root and s<=2]
        return ((bass or grip)[0],)
    if a==f.HIGH:
        best=max(grip[-2:],key=lambda v:m.power[v[0]]+.047*(v==grip[-1]))
        return (best,)
    if closing:return grip
    if a==f.TREBLE:
        sub=[p for p in grip if p[0]>=2]
        if len(sub)<2:sub=grip[-2:]
        size=int(np.clip(round(m.width),2,min(4,len(sub))))
        return tuple(sub[-size:])
    if step.place.slide:return grip
    if len(grip)<4:return grip
    n=int(np.clip(round(m.width+.11),3,len(grip)))
    if step.entry and len(grip)<=4 and (not thumb or m.width>3.45):n=len(grip)
    # In a compact jazz voicing the inner string is damped by the bass
    # finger. A weak return through the treble need not re-sound it.
    if n<len(grip) and grip[0][0]<2 and grip[1][0]==grip[0][0]+1:
        low,inner=grip[:2]
        if low[1]>[40,45][low[0]] and (thumb or m.power[inner[0]]<.67*m.power[low[0]]):
            if all(p[0]==low[0]+i for i,p in enumerate(grip)):
                return (low,)+grip[2:n+1]
    if thumb:
        # The thumb and the two outside fingers are strong in some
        # pinches. A quiet interior string is not a request to strum it.
        if len(grip)>=4 and not step.entry and (m.width<3.48 or m.power[grip[1][0]]<.155):
            n=min(n,3)
        if n<len(grip):return (grip[0],)+grip[-(n-1):]
    if len(grip)>n and not step.entry and m.low<.23 and sum(m.power[:2])<.09:
        return grip[-n:]
    return grip[:n]
