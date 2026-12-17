"""Develop a treble line inside a held guitar part.

Learned conditional intervals, a harmonic plan and a phrase contour
jointly choose neighbouring finger moves at the heard accents. All
versions of one position remain playable under the resting fingers.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from . import arc,cantus,grips
from .strings import TUNING
from .harmony import chord

MODEL='cantus_2'
def alternatives(g,base,key,step):
    """Allow adjacent fingers and a free treble string. Keep the sounding
    bass, never assume a second hand for the extra top voice."""
    shape=g.voicing
    if not shape or step.place.slide or step.place.voice=='low':return (shape,)
    other=shape[:-1];s,p=shape[-1]
    h=g.harm
    output=[shape]
    if s<2:return tuple(output)
    if len(shape)>2 and not step.entry and not g.finish:
        if step.place.gain<1.12:output.append(shape[:-1])
    allowed=set(h.notes)
    if not g.finish and not step.entry:
        allowed.update((h.root+n)%12 for n in (2,5,9) if (h.root+n)%12 in key.scale)
        if len(shape)==1:allowed.update(key.scale)
    for i in range(max(2,s-1 if not other else s),min(6,s+2)):
        for pitch in range(p-5,p+8):
            if pitch%12 not in allowed:continue
            if pitch<=max((v for r,v in other),default=44)+1:continue
            fret=pitch-TUNING[i]
            if not 0<=fret<=17:continue
            if other and i-other[-1][0]>2:continue
            if i==s+1 and other:
                # Extend continuously onto the next string where
                # possible. Keep the original hand under the new note.
                if pitch>p+1 and len(shape)<5:part=shape+((i,pitch),)
                elif g.up or len(shape)<3:part=other+((i,pitch),)
                else:continue
            else:part=other+((i,pitch),)
            if any(abs(q-pitch)==1 for r,q in part[:-1]):continue
            if any(pitch%12==q%12 for _,q in part[:-1]) and pitch%12 not in h.notes:continue
            resting={r:n for r,n in base if r<i}
            resting.update(part)
            if not grips.possible(tuple(sorted(resting.items()))) or not grips.possible(part):continue
            hit=[q-TUNING[r] for r,q in resting.items() if q>TUNING[r]]
            if hit and max(hit)-min(hit)>3+(min(hit)>7):continue
            if (step.entry or g.finish) and len(part)>=3 and len({n%12 for r,n in part})<3:continue
            output.append(part)
    return tuple(dict.fromkeys(output))

def landmarks(spec,pulse):
    result=[]
    for j,v in enumerate(spec):
        if v.place.voice=='low':continue
        if not result or v.entry or j==len(spec)-1:
            result.append(j);continue
        age=v.time-spec[result[-1]].time
        if age<max(.174,.407*pulse):continue
        # Count the audible phrase, not the velocity of the pick. A
        # quick return can inherit the previous melody or let it ring.
        priority=(v.place.gain+.48*v.place.certainty+.21*(v.duration>.31)
                  +.29*(v.place.voice=='high')+age/(2.1*pulse))
        if priority>2.04 or age>pulse*1.48:result.append(j)
    return result

def crossing(events,intent):
    heard=[max(g.notes) for g in events if g.multi and g.notes]
    if not heard:heard=[max(events[-1].notes)]
    history=tuple(([heard[0]]*5+heard)[-5:])
    last=intent.harmonic_run[-1] if intent.harmonic_run else None
    h=chord(last.root,last.quality) if last and last.quality in cantus.INTERVALS else None
    return history,h

def carried(choices,goal,style):
    if len(choices)<=1:return choices[0]
    for shape in choices:
        if goal==shape[-1][1] and len(shape)<=len(choices[0])+(not style):return shape
    return choices[0]

def journey(rows,all_shapes,idx,intent,spec,envelope,past,h0,seed):
    """Beam search across the sparse high voice. Learn the cost of moving
    each note in context, including across grip changes. Repeated contacts
    inside the same held shape are scored together afterwards."""
    n=len(rows)
    rng=np.random.default_rng([int(seed),int(intent.turn),72645])
    hist=np.tile(past,(n,1,1))
    values=np.zeros((n,1))
    counts=np.zeros_like(values,'i')
    start=np.zeros_like(values,'i')
    unresolved=np.zeros_like(values,bool)
    path=np.zeros((n,1,0),'i')
    pulse=max(.204,intent.pulse)
    t=np.array([spec[j].time for j in idx])/pulse
    gap=np.diff(t,prepend=t[0]-.69)
    origin=spec[0].place.offset/pulse
    phase=t/max(1.,t[-1])
    contour=np.stack([np.interp(phase,arc.X,seq) for seq in envelope.line])
    original=np.array([[row[j].pitch for j in idx] for row in rows])
    target=contour-np.mean(contour,axis=1,keepdims=True)+np.median(original,1,keepdims=True)
    states=np.array([[(g.harm.root,cantus.code(g.harm.quality)) for g in row] for row in rows])
    for k,j in enumerate(idx):
        step=spec[j]
        landing=step.entry or j==len(spec)-1
        last=states[:,idx[max(0,k-1)]]
        if k==0 and h0:last=np.tile([h0.root,cantus.code(h0.quality)],(n,1))
        order=np.stack([last,states[:,j],states[:,idx[min(len(idx)-1,k+1)]]],1)
        fullness=np.array([min(.91,.32*(len(row[j].voicing)-1)) for row in rows])
        meta=np.column_stack([np.tile([intent.key.tonic,int(intent.key.minor),origin+t[k],
                   gap[max(0,k-1)],gap[k],gap[min(len(idx)-1,k+1)]],(n,1)),fullness])
        size=values.shape[1]
        x=cantus.encoded(hist.reshape(-1,5),np.repeat(order,size,0),np.repeat(meta,size,0))
        prob=cantus.probabilities(x,cantus.weights(MODEL)).reshape(n,size,-1)
        groups=[q[j] for q in all_shapes]
        cap=max(len(g) for g in groups)
        pitch=np.zeros((n,cap),'i');grade=np.full((n,cap),-10000.)
        tension=np.zeros((n,cap),bool)
        for l,options in enumerate(groups):
            g=rows[l][j]
            C=g.harm
            for r,q in enumerate(options):
                v=q[-1][1]
                pitch[l,r]=v
                tension[l,r]=v%12 not in C.notes
                natural=q==g.voicing
                grade[l,r]=(.26+.31*landing)*natural-.19*tension[l,r]
                grade[l,r]-=.13*abs(len(q)-len(g.voicing))+.098*abs(v-g.pitch)
                if j==len(spec)-1:
                    grade[l,r]+=.41*(v%12==C.root)+.27*(v%12 in C.notes)
        grade-=.183*np.minimum(10.,abs(pitch-target[:,k,None]))
        delta=pitch[:,None]-hist[:,:,-1,None]
        dist=abs(delta)
        interval=(delta+cantus.K).clip(0,2*cantus.K)
        suffix=np.take_along_axis(prob,interval,axis=2)
        difference=np.diff(hist,axis=-1)
        turn=difference[:,:,-1,None]*delta<0
        move=dist!=0
        continue_up=(difference[:,:,-2,None]==difference[:,:,-1,None])&(difference[:,:,-1,None]==delta)
        # Distinguish a sustained common note, a real step and an
        # unresolved upper neighbour. Do not force a change at each
        # stroke or declare a single bass interruption a new line.
        # A repeated upper note is common in the transcription of a
        # held chord. Normalize the repeat decision separately from
        # which finger is best once the voice starts moving.
        log_repeat=prob[:,:,cantus.K]
        dominance=(log_repeat-np.log(np.maximum(.0001,1.-np.exp(log_repeat))))
        elapsed=t[k]-t[start]
        inertia=np.maximum(.0,elapsed-.84)+.53*np.maximum(.0,counts-1)
        intent_to_move=dominance.clip(.0,3.2)*np.tanh(.88*inertia)
        transition=.61*suffix+grade[:,None]
        transition-=(.61*intent_to_move+1.14*inertia.clip(.0,2.6))[:,:,None]*(~move)
        transition+=.53*((dist<=4)&move)-.22*np.maximum(dist-6,0)
        transition-=.48*continue_up*move
        transition-=np.minimum(3.,counts[:,:,None]*.93)*(~move)
        transition+=.35*((abs(difference[:,:,-1,None])>=4)&turn&(dist<=3))
        transition+=unresolved[:,:,None]*(.55*((dist<=2)&move)-.76*tension[:,None]-.79*(dist>3))
        tension_weight=np.where(step.place.gain>1.14,.27,.0)
        transition-=tension_weight*tension[:,None]
        # The perturbation is at the fingering level, shared by all
        # histories. It cannot change the rhythmic clock or the key.
        transition+=rng.uniform(-.23,.23,(n,1,cap))
        total=values[:,:,None]+transition
        live=total.reshape(n,-1)
        width=min(11,live.shape[1])
        pick=np.argsort(-live,axis=1)[:,:width]
        z=np.arange(n)[:,None]
        prev,option=pick//cap,pick%cap
        values=live[z,pick]
        change=move[z,prev,option]
        start=np.where(change,k,start[z,prev])
        counts=np.where(change,0,counts[z,prev]+1)
        unresolved=tension[z,option]
        hist=np.concatenate([hist[z,prev,1:],pitch[z,option,None]],-1)
        path=np.concatenate([path[z,prev],option[...,None]],-1)
    return path[:,0,:],target

def play(pool,positions,spec,events,intent,context,seed):
    if not pool or len(events)<3 or len(spec)<4:return pool,None
    guides=landmarks(spec,intent.pulse)
    if len(guides)<3:return pool,None
    history,h0=crossing(events,intent)
    n=len(pool)
    choices=[ [alternatives(g,base,intent.key,v) for g,base,v in zip(row,grips_,spec)]
                          for row,grips_ in zip(pool,positions)]
    paths=[[g.harm for g,q in zip(row,spec) if q.entry] for row in pool]
    end=max(1.,float(pool[0][-1].pos+pool[0][-1].gap))
    center=float(np.median(history))
    envelope=arc.develop(events,intent,context,paths,end,np.full(n,end/len(guides)),seed,center,51,79)
    path,target=journey(pool,choices,guides,intent,spec,envelope,history,h0,seed)
    result=[];describe=[]
    phase=np.array([g.pos/end for g in pool[0]])
    for i,row in enumerate(pool):
        melody=dict(zip(guides,path[i]))
        pressure=np.interp(phase,arc.X,envelope.emphasis[i])
        pressure-=pressure.mean()
        original=[g.pitch for g in row]
        after=[];goal=None;grp=-1
        for j,(g,q,v) in enumerate(zip(row,choices[i],spec)):
            if grp!=v.group:goal=None
            grp=v.group
            if j in melody:
                held=q[melody[j]]
                goal=held[-1][1]
            else:
                # Let an intermediate brush play through a different
                # string range. A short, unsupported glint above a
                # grip should not re-strike the high voice by default.
                weak=v.place.gain<.86 or v.duration<.27
                if weak and v.place.voice=='high' and not intent.cycle.thumb:
                    voices=[s for s in q if 0<abs(s[-1][1]-(goal or g.pitch))<=3]
                    held=min(voices,key=lambda s:abs(s[-1][1]-g.pitch)+.27*len(s)) if voices else q[0]
                else:held=carried(q,goal,intent.cycle.thumb)
            active=j in melody
            focus=1. if active or v.place.voice=='low' else .82
            gain=np.exp(np.clip(pressure[j]*.97,-.31,.36))*focus
            after.append(replace(g,voicing=held,pitch=held[-1][1],level=float(g.level*gain),
                   stroke=len(held)>1,up=g.up if len(held)>1 else None))
        result.append(after)
        describe.append(dict(model=MODEL,arc=arc.MODEL,departures=sum(g.pitch!=p for g,p in zip(after,original)),
             curve=pressure.round(3).tolist(),anchors=guides,start=original,
             top=[g.pitch for g in after],voice=[after[j].pitch for j in guides]))
    return result,describe

def emphasize(notes,spec,line,thumb):
    """Balance a moving voice above the resting grip while leaving the
    bass thumb free to articulate a different note length."""
    leads=line['anchors']
    result=list(notes)
    previous=None
    for j,(g,v) in enumerate(zip(notes,spec)):
        anchor=j in leads
        if not g.multi or v.place.voice=='low':continue
        before=previous
        if anchor:previous=g.notes[-1]
        new=anchor and (before!=previous)
        changed=anchor and line['start'][j]!=line['top'][j]
        prev=before is not None and anchor and before!=previous
        carry=(changed or prev) and not v.place.slide
        size=len(g.strings)
        drive=np.array(g.dynamics or (1.,)*size)
        held=np.asarray(g.string_hold or (g.duration,)*size).copy()
        if thumb:
            # A bass below two plucked strings can speak through the
            # next upper attack only if this hand stays at the grip.
            if v.place.voice=='both':
                drive[0]=max(1.,drive[0])*(1.17 if v.entry else 1.04)
                if len(drive)>3:drive[1:-2]*=.66
                if j+1<len(notes):
                    other=notes[j+1];s,p=g.strings[0]
                    if spec[j+1].group==v.group and s not in dict(other.strings):
                        remain=v.place.low
                        k=j+1
                        while k<len(notes) and spec[k].group==v.group and s not in dict(notes[k].strings):k+=1
                        bound=notes[k].t-g.t if k<len(notes) else other.t-g.t+other.duration
                        held[0]=max(held[0],min(remain,bound))
        if anchor and (new or changed or g.pitch_paths):
            aim=1.32 if carry else 1.08
            if thumb:aim*=.94
            baseline=drive[:-1]
            weight=.82 if carry else .52
            drive[-1]=(1.-weight)*drive[-1]+weight*max(aim,np.mean(baseline)*aim)
            if not thumb and len(drive)>=3 and not v.entry:
                drive[0]*=.76 if changed else .91
                if carry:drive[1:-1]*=.86
            if carry and held[-1]<g.duration*.79:
                held[-1]=min(v.following,g.duration)*.91
                held[-1]=max(held[-1],g.offsets[-1]+.043 if g.offsets else .056)
        # The transfer is internal to a chord. Keep phrase dynamics
        # separately, rather than adding volume with every high note.
        drive=(drive/np.sqrt(np.mean(drive**2))).clip(.13,1.96)
        result[j]=replace(g,dynamics=tuple(map(float,drive)),string_hold=tuple(map(float,held)),
                   duration=float(max(held)))
    return result
