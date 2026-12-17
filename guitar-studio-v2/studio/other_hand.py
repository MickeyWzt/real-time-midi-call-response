"""Coordinate played treble and independent thumb motion.

Two guitarists need not pronounce every chord in the same register or
even rearticulate every note of a grip. A conditional model proposes
single contacts. A hand planner checks the notes still sounding at that
instant and selects reachable motions with an approach and a destination.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from . import grips,interplay as m
from .events import Touch
from .strings import TUNING

ENABLED=True

def held_at(performance,j,at):
    idle={}
    for k in range(j,-1,-1):
        x=performance[k]
        if x.t<at-2.5:break
        for u,d in zip(x.strings,x.string_hold or (x.duration,)*len(x.strings)):
            if u[0] not in idle:idle[u[0]]=u[1] if x.t+d>at else None
    return {s:p for s,p in idle.items() if p is not None}

def shrink(g,s,cap):
    if s not in dict(g.strings):return g
    old=g.string_hold or (g.duration,)*len(g.strings)
    new=tuple(min(d,cap) if q==s else d for d,(q,p) in zip(old,g.strings))
    return replace(g,string_hold=new,duration=max(new))

def present(g):
    return {s:p for s,p in g.strings}

def possibilities(left,right,base,ringing,key,h,meter,pluck,role):
    low=min(left.notes);high=max(left.notes)
    after=max(right.notes)
    middle=set(n%12 for n in h.notes)
    pressed=[p-TUNING[s] for s,p in base.items() if p>TUNING[s]]
    bottom=min(pressed,default=1)
    top=max(pressed,default=4)
    candidates=[]
    for u in range(6):
        open_note=TUNING[u]
        contacts=set()
        for shape in (present(left),present(right),base):
            if u in shape:contacts.add(shape[u])
        for p in range(open_note+max(0,bottom-2),open_note+min(18,top+2)+1):
            if p%12 in middle or (u>=2 and p%12 in key.scale and min(abs(p-high),abs(p-after))<=2):
                contacts.add(p)
        for p in sorted(contacts):
            if p-open_note<0 or p-open_note>19:continue
            known=(u,p) in left.strings
            joined=(u,p) in right.strings
            source=0 if known else 1 if joined else 2 if p==open_note else 3
            if p%12 not in middle and not (u>=2 and p%12 in key.scale and 0<abs(p-after)<=2):continue
            active=dict(ringing)
            active[u]=p
            if not grips.possible(tuple(sorted(active.items()))):continue
            if any(q!=u and abs(v-p)<=1 for q,v in ringing.items()):continue
            # Either part of the resting grip or a substitution within
            # normal reach while the neighbouring notes remain depressed.
            if not known and not joined:
                grip=dict(base)
                grip[u]=p
                if not grips.possible(tuple(sorted(grip.items()))):continue
            if p>high+6 or p<low-9:continue
            if p!=open_note and min(abs(p-open_note-top),abs(p-open_note-bottom))>4:continue
            career=0 if u<2 else 1 if u<4 and p<high-2 else 2
            try_voice=role==career
            prob=np.log(.001+pluck[u])+.65*np.log(.008+meter[u,source])
            if career==2:
                # Work with the tension on the way out and the interval
                # taken back in. Do not generate a new scale run.
                diff=p-high;landing=after-p
                prob+=1.12*(diff*landing<0 and abs(diff)<=4 and abs(landing)<=3)
                prob+=.79*(1<=abs(landing)<=2)+.44*(0<abs(diff)<3)
                prob-=1.49*(diff==0 and p==after)
                prob-=.36*max(0,abs(landing)-4)
                if p%12 not in middle:prob-=.21
            if career==0:
                prob+=.64*(p%12 in (h.root,(h.root+7)%12))
                prob-=.42*(p==low and p==min(right.notes))
            if u in ringing and ringing[u]==p:prob-=.38
            prob+=1.32*try_voice+.34*known+.19*joined
            candidates.append((float(prob),u,p,career))
    return sorted(candidates,reverse=True)

def moment(slot,left,right,spec,projection,gesture,beat):
    parts=projection[slot]
    i=int(np.argmax(parts))
    center=.25+i/6.
    fraction=.55*center+.45*(.5+.25*gesture[slot,0])
    start=left.t
    gap=right.t-start
    measured=gap*fraction
    # The same beat can support swung returns, a pickup at the next
    # subdivision, or a deliberate offbeat between thumb attacks.
    unit=spec.step if spec else beat*.25
    n=round(gap/unit)
    if n>=2 and abs(gap-n*unit)<.40*unit:
        k=max(1,min(n-1,round(measured/unit)))
        grid=gap*k/n
        if abs(grid-measured)<.64*unit:measured+=.83*(grid-measured)
    return float(np.clip(start+measured,start+.104,right.t-.102))

def heard_phase(cycle,at):
    """How much of this part of the recurring pulse was actually heard?"""
    layout=cycle.coordination
    phase=cycle.places[cycle.entry].offset+at
    slot=layout.location(phase)
    count=0
    for bar,known in zip(layout.history,layout.known):
        if not known[slot]:continue
        count+=1
        if bar[slot][0]>.5:return True,count
    return False,count

def propose(notes,taps,steps,row,info,events,intent):
    ids=m.mainnotes(notes)
    if len(ids)<4 or not ENABLED:return ()
    head=[notes[i] for i in ids]
    # Source statistics remain independent of the future route.
    prior=m.prior(events[-25:])
    context=np.tile(prior,(len(head)-1,1))
    x=m.design(head,intent.pulse,context)
    mass,phase,kind,shape=m.interpret(m.predict(x))
    chance=1.-mass[:,0]
    neck=info['left_hand']
    positions={j:{s:q+TUNING[s] for s,q in enumerate(v) if q is not None}
               for j,v in enumerate(neck)}
    thumb=intent.cycle.thumb
    pool=[];budget=.0
    for j,(a,b) in enumerate(zip(ids,ids[1:])):
        if b-a>1:continue
        left,right=notes[a],notes[b]
        gap=right.t-left.t
        if not .221<gap<=.918:continue
        if any(left.t<q.at<right.t for q in taps):continue
        if left.pitch_paths or left.fret_lift:continue
        if steps[a].group not in positions:continue
        base=positions[steps[a].group]
        same=steps[a].group==steps[b].group
        if not same and gap<.29:continue
        if abs(max(left.notes)-max(right.notes))>9:continue
        repeated=(max(left.notes)==max(right.notes))
        chain=(j>0 and repeated and max(head[j-1].notes)==max(left.notes))
        top=bool(steps[a].place.voice=='high' or min(left.notes)>=53)
        p=chance[j]
        importance=float(p*(1.+.37*repeated+.57*chain))
        budget+=min(.92,importance)
        role=2 if not thumb and (top or repeated) else int(np.argmax(
            [mass[j,1:3].sum(),mass[j,3:5].sum()*.74,mass[j,5:].sum()]))
        best=int(np.argmax(mass[j,1:]))
        at=moment(best,left,right,intent.cycle.coordination,phase[j],shape[j],intent.pulse)
        ringing=held_at(notes,a,at)
        options=possibilities(left,right,base,ringing,intent.key,row[a].harm,kind[j],
                        mass[j,1:]/max(.002,p),role)
        if not options:continue
        quality,s,n,voice=options[0]
        observed,known=heard_phase(intent.cycle,at)
        if known and not observed and intent.cycle.confidence>=.71:
            # A stable thumb ostinato is its own voice. If the player
            # consistently leaves this subdivision open, answer above
            # the bass instead of inventing a new bass accent.
            if voice==0:continue
            if voice==1 and p<.55:continue
            if known>1 and not chain and p<.35:continue
        if not same and n!=present(left).get(s) and n!=present(right).get(s):continue
        previous=next((q for q in notes[:a+1][::-1] if s in present(q)),None)
        if previous and previous.t+previous.duration>at and previous.pitch_paths:continue
        # Retain a thumb which is deliberately holding the floor.
        if thumb and voice==0 and s in ringing and p<.62:continue
        if not thumb and p<.28 and voice!=2:continue
        if importance<.067:continue
        filling=1. if voice==2 and chain else .35 if same else .0
        merit=np.log(importance+.011)+.22*quality+filling+.23*(left.gain<right.gain)
        v=shape[j,s]
        dt=right.t-at
        limit=max(.054,dt-(.022 if same else .045))
        duration=float(np.clip(dt*np.exp(v[2]*.54)*.84,.051,limit))
        gain=np.exp(np.clip(float(v[1]),-1.81,-.43))*np.sqrt(left.gain*right.gain)
        gain=float(np.clip(gain*(.91 if voice==2 else .81),.124,.64))
        action='finger' if thumb else 'pick'
        if s in ringing:
            delta=n-ringing[s]
            if 0<abs(delta)<=3 and min(n,ringing[s])>TUNING[s]:
                action='hammer' if delta>0 else 'pull-off'
        accent=Touch(at,duration,((s,int(n)),),gain,articulation=action,dynamics=(1.,),
                     string_hold=(duration,),offsets=(0.,))
        pool.append((float(merit),int(a),accent,float(p)))
    take=min(int(np.floor(budget+.42)),max(1,len(ids)//5))
    accepted=[]
    for candidate in sorted(pool,key=lambda v:v[0],reverse=True):
        if len(accepted)>=take:break
        if any(abs(x[2].t-candidate[2].t)<.68*intent.pulse+.27 for x in accepted):continue
        accepted.append(candidate)
    return tuple(sorted(accepted,key=lambda v:v[1]))

def perform(notes,taps,steps,row,info,events,intent):
    candidates=propose(notes,taps,steps,row,info,events,intent)
    if not candidates:return notes,taps
    planned=list(notes)
    data=[];indices=list(range(len(notes)))
    for value,j,v,probability in candidates:
        k=indices[j]+1
        s=v.strings[0][0]
        for i in range(k-1,-1,-1):
            left=planned[i]
            if s not in present(left):continue
            if left.t+left.duration>v.t:
                planned[i]=shrink(left,s,v.t-left.t)
            break
        planned.insert(k,v)
        data.append(dict(index=k,string=int(6-s),pitch=int(v.notes[0]),gain=round(v.gain,4),
                     at=round(v.t,4),likelihood=round(probability,4),merit=round(value,4)))
        for i in range(j+1,len(indices)):indices[i]+=1
    info['change_slots']=[indices[i] for i in info['change_slots']]
    if info.get('upper_part'):info['upper_part']['played_indices']=indices
    info['independent']=dict(model=m.NAME,notes=data)
    return planned,[replace(t,after=indices[t.after]) for t in taps]
