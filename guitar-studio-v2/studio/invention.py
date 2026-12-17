"""Phrase-level search over a learned expressive guitar language.

First choose a harmonic field and the amount of space in the answer. Query the
model for the next contact, leaving holes for continued input. Compare full
contrasting phrases, including against previous audible answers. Only the
winning contour is realized as physical string gestures.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import Counter
import math
import numpy as np
from scipy.special import log_softmax
from .language import artist,vector,nearest,GAPS,DUR,ENERGY,TIMES,INTERVALS,goal_hint
from .harmony import field,chord
from .strings import TUNING
from .tonal import MODES
from .dialogue import Intent,Context
from .phrasing import weave
from .arc import develop
from . import figures,relationship,breathing

@dataclass(frozen=True)
class Movement:
    pos:float
    gap:float
    pitch:int
    harm:object
    stroke:bool
    level:float
    ring:float
    express:float
    up:bool
    weight:float
    finish:bool
    shaped:bool=False
    voicing:tuple=()

def prime(net,events,intent,context):
    state=None
    history=list(events[-42:])
    if context.last and not intent.changed:
        # The prior reply matters, including the note at which it was interrupted.
        trail=context.last
        for rows,feel,key in [(trail.user[-6:],trail.feel,trail.key),(trail.response[-9:],trail.feel,trail.key)]:
            for j,g in enumerate(rows):
                prev=rows[j-1] if j else None
                v=vector(g.notes,max(prev.notes) if prev else None,key.tonic,key.minor,
                         (g.t-prev.t)/feel.local if prev else 0,g.duration/feel.local,g.gain,
                         (g.t-rows[0].t)/feel.local,feel.local,g.up,g.root,g.quality,trail.support)
                state,_=net.step(v,state)
    for j,g in enumerate(history):
        prev=history[j-1] if j else None
        v=vector(g.notes,max(prev.notes) if prev else None,intent.key.tonic,intent.key.minor,
                (g.t-prev.t)/intent.pulse if prev else 0,g.duration/intent.pulse,g.gain,
                (g.t-events[0].t)/intent.pulse,intent.pulse,g.up,g.root,g.quality,intent.strummed)
        state,z=net.step(v,state)
    return state,z

def scale_length(events,intent,mode):
    f=intent.feel
    beats=(events[-1].t-events[0].t)/f.local+min(1.8,events[-1].duration/f.local)
    measured=(events[-1].t-events[0].t)/f.local/max(1,len(events)-1)
    typical=float(np.clip(.42*f.density+.58*measured,.235,1.65))
    if len(events)<3:typical=min(1.,typical)
    density=typical
    if intent.support:
        return min(2.5,max(1.25,beats*.48)),max(.5,typical)
    for_role={'develop':1.17,'invite':.78,'echo-space':.63,'yield':.53,'groove':1.06,
              'counterline':.92,'listen-back':.79,'resolve':.84,'recall':.94}
    ratio=for_role.get(intent.role,.91)
    if mode=='space':
        density=min(1.63,max(.78,density*1.40))
    if intent.strummed and intent.role in ('counterline','develop'):
        # A short, detached chord call still carries a pulse. A pickup is a
        # different texture, not an instruction to speed up the whole reply.
        density=min(1.32,density*(.96 if intent.detached>.24 else .83))
    if len(events)<=2:
        return (2. if mode!='develop' else 3.5),max(.65,min(1.,density))
    length=beats*ratio
    if mode=='develop':length=max(length,4.5)
    length=float(np.clip(length,2.18,min(21.,10.6/f.local,(len(events)+.6)*density*1.20)))
    # End on a played pulse; leave the cadence room rather than squeezing
    # an arbitrary number of gestures into a rounded target duration.
    if length>6. and f.reliable>.45:
        unit=2. if f.meter==4 else 1.5
        length=max(3.,round(length/unit)*unit)
    else:
        length=round(length*2)*.5
        if f.reliable>=.52 and f.density>.78 and length>=3.25:length=float(round(length))
    return length,density

def _pick(z,rng,temp):
    # Stochastic choice only within high scoring, musically valid alternatives.
    near=z>=z.max(axis=-1,keepdims=True)-3.4
    return np.argmax(np.where(near,z+np.clip(rng.gumbel(size=z.shape),-2.9,3.)*temp,-1.e9),axis=-1)

def end_note(pool,center,past,which,key,role):
    options=np.arange(40,85)
    pc=options%12
    may=np.isin(pc,list(pool.notes))
    target=center+(which%3-1)*2.
    weight=.15*abs(options-target)+.071*abs(options-past)
    weight-=.91*(pc==pool.root)+.33*(pc==key)
    if role in ('develop','invite','counterline'):weight+=.55*(options==past)
    return int(options[np.argmin(np.where(may,weight,1.e6))])

def draw(events,intent,context,mode,seed):
    net=artist()
    key=intent.key
    f=intent.feel
    theme=intent.theme
    length,pace=scale_length(events,intent,mode)
    role=intent.role
    n=12 if not intent.support else 6
    playtime=breathing.propose(events,intent,length,pace,mode,seed,n)
    shaped=playtime.use if playtime is not None else np.zeros(n,bool)
    rng=np.random.default_rng([int(seed),context.count,782217])
    h,z=prime(net,events,intent,context)
    h=tuple(np.repeat(k[None,:],n,0) for k in h)
    z=np.repeat(z[None,:],n,0)
    chordal=intent.strummed and role not in ('counterline','invite') and len(events)>=2
    style='chords' if chordal or intent.support else 'line'
    alternatives=[field(intent,length,style,seed+j,context,rng) for j in range(3 if n>6 else 1)]
    paths=[alternatives[i%len(alternatives)] for i in range(n)]
    # The new phrase can inhabit a different register, but has to connect
    # back to the actual instrument range heard in the call.
    reg=intent.register
    if intent.strummed:reg=np.clip(reg+1.4,48.,70.)
    if intent.support:reg=np.clip(reg-6.,46.,57.)
    if role=='counterline' and not intent.strummed:reg+=4.5
    if len(events)>2 and reg<44:reg+=2.
    span=float(np.clip(.57*intent.span+3.53,5.,14.))
    last=round(reg) if intent.strummed else max(events[-1].notes)
    prev=np.full(n,last,dtype=int)
    goal=np.array([end_note(p[-1],reg,last,i//2,key.tonic,role) for i,p in enumerate(paths)])
    pos=np.zeros(n)
    gap=np.zeros(n)
    step=np.arange(n)
    rankings=np.zeros(n)
    active=np.ones(n,bool)
    answers=[[] for _ in range(n)]
    signs=np.array([1 if j%4 in (0,1,2) else -1 for j in range(n)])
    known=np.array(key.weights)
    memory=np.array(key.profile)
    theme_len=len(theme.contour)
    density=np.clip(pace*np.array([.87,1.,1.17,.93,1.06,1.16]*2)[:n],.18,1.4)
    heights=np.tile([.49,.68,.34,.61],3)[:n]
    arches=np.tile([1.,1.,-1.,1.],3)[:n]
    surprise=role in ('invite','develop','counterline')
    if reg<46:arches[:]=1.
    pitch_floor=max(40,math.floor(reg-span*1.1)-1)
    pitch_ceil=min(85,math.ceil(reg+span*1.25)+3)
    previous_interval=np.zeros(n)
    last_stroke=np.zeros(n,dtype=bool)
    percussive=np.mean([g.duration for g in events])/f.local<.60
    heard=np.asarray(f.units)
    subdivision=bool(len(heard)>=3 and np.mean(heard<.43)>=.18)
    # Distinguish incidental human placement from a recurring triplet or
    # sixteenth pulse. Give the clock freedom only where the player did.
    ternary=(len(heard)>=4 and np.mean((abs(heard*3-np.rint(heard*3))<.06)&
                (abs(heard-np.rint(heard))>.09))>=.36 and f.swing<.55)
    step_width=(1/3 if ternary else (.25 if subdivision else .5))
    shortest=(np.percentile(heard,14) if len(heard) else pace)
    rel=np.clip((f.reliable-.13)*1.68,.2,1.)
    anchor=intent.pedal
    pattern=figures.analyse(events,intent)
    if anchor is not None:
        # A repeated bass under a changing response is common in riffs.
        # Recover its accents without requiring the same sequence of notes.
        goal[::2]=anchor
        rooted=np.array([g.notes[0]==anchor for g in events])
        located=np.flatnonzero(rooted)
        onsets=np.asarray([g.t for g in events])
        length_across=(onsets[located]-onsets[0])/f.local
        intervals=np.diff(length_across)
        pedal_rate=float(np.clip(np.median(intervals),.25,1.5)) if len(intervals) else pace
        pedal_ratio=float(rooted.mean())
        reg+=min(3.,.27*span)
        if pattern.weight>.16:span=max(span,pattern.reach)
        if anchor<=reg+1.5:
            pitch_ceil=min(85,max(pitch_ceil,anchor+round(np.clip(max(intent.span,span)+2.,9.,17.))))
    arc=develop(events,intent,context,paths,length,density,seed,reg,pitch_floor,pitch_ceil)
    guide=figures.plan(pattern,arc,paths,length,np.random.default_rng([12351,int(seed),context.count]))
    if len(events)>=3 and not intent.support:
        for j,path in enumerate(paths):
            if anchor is not None and j%2==0:continue
            center=.33*reg+.67*arc.end[j]
            goal[j]=end_note(path[-1],center,last,j//3,key.tonic,role)
    for i in range(38):
        if not active.any():break
        heads=net.heads(z)
        progress=np.clip(pos/length,0.,1.)
        left=length-pos
        slot=np.array([min(len(p)-1,int(v*len(p))) for p,v in zip(paths,progress)])
        current=[path[j] for path,j in zip(paths,slot)]
        end_gate=np.clip(np.maximum(.44,.7*density),.48,1.25)
        closing=((left<=end_gate+np.minimum(.44,density*.65))&(i>=1))|(i==37)
        if i==0:closing[:]=False
        # Phrase contours favour a point of intensity and then relaxation.
        crest=np.sin(np.pi*np.clip(np.where(progress<heights,.5*progress/heights,
                      .5+.5*(progress-heights)/(1.-heights)),0.,1.))
        ideal=reg+arches*(.65*crest-.14)*span
        contour,air,bulk,emphasis=arc.at(progress)
        ideal=ideal*(1.-.74*arc.strength)+contour*(.74*arc.strength)
        accent=1.-np.minimum(1.,abs(pos-np.rint(pos))*2.)
        if theme_len:
            slot_m=i%theme_len
            rhythm=theme.rhythm[slot_m]
            motif_step=theme.contour[slot_m]
            power=theme.attack[i%len(theme.attack)]
        else:rhythm=pace;motif_step=0;power=1.
        # Choose duration to the *next* movement. Model likelihood, measured
        # density and rhythmic cells all contribute; the ending is not truncated.
        # Shape a different density curve for each candidate. A relaxation in
        # the middle creates space for a continuation instead of equal slots.
        breath=np.exp(-.5*((progress-heights-.065)/.105)**2)
        release=np.clip((progress-.63)/.26,0.,1.)
        want=np.clip(density*(1.+.43*release-.16*crest+.62*breath),.18,1.86)
        want*=np.exp(air*.64*arc.strength)
        if anchor is not None:
            want=.70*density+.30*want
        rhythm=float(np.clip(rhythm,.18,2.))
        allowed=left[:,None]-GAPS
        expect=GAPS[None,:].astype('d')
        dz=heads['spacing']*(.49 if i else .34)
        dz=dz-1.68*abs(np.log(expect/want[:,None]))
        dz-=(.65 if i<theme_len else .155)*abs(np.log(expect/rhythm))
        dz+=.48*(abs((pos[:,None]+expect)*2-np.rint((pos[:,None]+expect)*2))<.065)
        dz+=.44*(abs(allowed-end_gate[:,None])<.194)
        if anchor is not None:
            dz-=2.7*np.maximum(0.,np.log(expect/(max(.25,pace)*1.42)))
            dz+=.65*(np.abs(expect-pedal_rate)<.08)*(prev[:,None]==anchor)
        if i>=2:
            run=np.asarray([sum(abs(a.gap-gap[j])<.012 for a in answer[-3:]) for j,answer in enumerate(answers)])
            dz-=np.maximum(0.,run[:,None]-1)*.96*(np.abs(expect-gap[:,None])<.01)
            dz+=1.16*(run[:,None]>=2)*(expect>gap[:,None])*(expect<=1.55)
        dz-=(1.65+1.3*rel)*(np.abs(expect/step_width-np.rint(expect/step_width))>.055)
        if len(heard):
            # A recurrent duration in the call can be projected or left open.
            familiar=np.exp(-np.min(abs(np.log(expect.T/np.maximum(.084,heard))),axis=1)*5.)
            dz+=familiar[None,:]*(.67+.33*rel)
            dz+=.57*rel*(abs(allowed-pace)<.095)
        if ternary:dz+=1.36*(np.abs((pos[:,None]+expect)*3-np.rint((pos[:,None]+expect)*3))<.055)
        if f.kind=='unmetered':dz*=.81
        if mode=='space':dz+=1.26*(expect>=.88)-.74*(expect<.46)
        if len(events)<3 and i==0:dz-=3.*(expect>1.01)
        if len(events)>3 and i>len(events)*(.56 if mode=='space' else .91):
            dz+=1.47*(expect>density[:,None])
        if intent.support:dz+=1.25*(expect>=.9)
        threshold=min(.76*pace,max(.166,.51*shortest))
        if not intent.support:
            guide.spacing(dz,expect,pos,progress)
            if pattern.contrast>.12:threshold=min(threshold,pattern.fast*.92)
        if f.kind=='unmetered' or mode=='develop':threshold*=.8
        valid=(GAPS*f.local>=(.108 if not chordal else .095))&(GAPS>=threshold-.01)
        valid=valid&(allowed>=np.clip(.55*density,.29,.72)[:,None])
        dz=np.where(valid,dz,-1.e4)
        gid=_pick(dz,rng,.78)
        spacing=GAPS[gid].astype('d')
        closing|=~valid.any(1)
        spacing=np.where(closing,np.maximum(.35,left),spacing)
        if playtime is not None:
            idx=min(playtime.gaps.shape[1]-1,i)
            selected=shaped&active
            closing=np.where(selected,i+1>=playtime.count,closing)
            spacing=np.where(selected,playtime.gaps[:,idx],spacing)
            gid=np.argmin(abs(GAPS[None,:]-spacing[:,None]),axis=1)
        horizon=np.clip(np.rint(left/np.maximum(.20,density)),2.,9.).astype('i')
        hint=np.stack([goal_hint(int(g-v),int(c),nearest(GAPS,dt if dt else pace))
               for g,v,c,dt in zip(goal,prev,horizon,gap)])
        goal_logits=log_softmax(net.shape(h[-1],hint),axis=-1)
        # A moving top voice can become the melody inside a chordal answer.
        notes=prev[:,None]+INTERVALS
        pc=notes%12
        diff=INTERVALS[None,:]
        supported=np.stack([np.isin(a,harm.notes) for a,harm in zip(pc,current)])
        local_motion=heads['motion']
        score=.47*local_motion+.37*goal_logits
        if playtime is not None and i:
            # Direction depends on the speed and accent of the figure.
            # Tend toward small steps in a run, with freedom across a rest.
            move=playtime.motion[:,idx,None]
            brisk=(spacing*intent.pulse<.175)&(gap*intent.pulse<.20)
            score+=shaped[:,None]*(.53*np.exp(-.5*((diff-move)/1.62)**2)
                        +.21*(np.sign(diff)==np.sign(move))
                        -.24*brisk[:,None]*np.maximum(.0,abs(diff)-3.))
        score+=.27*np.take_along_axis(heads['degree'],(pc-key.tonic)%12,axis=1)
        score-=.114*abs(notes-ideal[:,None])
        above=contour-reg
        pull=arc.strength*(.124+.118*np.minimum(1.,abs(above)/6.))
        score-=pull[:,None]*np.minimum(abs(notes-contour[:,None]),15.)
        score-=.135*abs(notes-goal[:,None])*(progress[:,None]**1.7)
        score-=.047*np.maximum(0,abs(diff)-6.)**1.52
        score-=1.28*(diff==0)*(1.-.27*percussive)
        if i:
            score-=1.17*(diff==0)
            score-=2.75*((notes==goal[:,None])&(left[:,None]-spacing[:,None]<1.8*density[:,None]))
        score+=1.70*known[pc]+.44*np.sqrt(memory[pc])
        score+=supported*(.35+.70*accent[:,None]+.24*(i==0))
        score+=.27*((pc==key.tonic)&(progress[:,None]>.66))
        score+=.28*((pc!=last%12)&(i==0))
        # Motifs can retain contour, invert it or fold a leap. It is a soft
        # pitch/rhythm cue that decays with the cell, never a copy operation.
        if theme_len and i>0:
            wish=np.clip(signs*theme.contour[(i-1)%theme_len],-9,9)[:,None]
            degree=.94 if i<=theme_len else .42
            score+=degree*(.55*(np.sign(diff)==np.sign(wish))+.60*np.exp(-.64*abs(diff-wish)))
        if i>=2:
            prior=np.array([a[-2].pitch if len(a)>=2 else last for a in answers])
            score-=.84*(notes==prior[:,None])
            score-=.91*((abs(previous_interval[:,None])>=6)&(np.sign(previous_interval[:,None])==np.sign(diff)))
            score-=3.3*((diff==0)&(previous_interval[:,None]==0))
        if i>=3:
            recent=np.array([([a[-1].pitch]*3+[o.pitch for o in a[-3:]])[-3:] if a else [last]*3 for a in answers])
            score-=.56*np.sum(recent[:,None,:]==notes[:,:,None],2)
            strides=np.diff(recent,axis=1)
            running=(strides>0).all(1)|(strides<0).all(1)
            score-=1.44*(running[:,None]&(np.sign(diff)==np.sign(strides[:,-1,None])))
        if len(events)>=3 and i<len(events):
            match=np.array([sum(o.pitch==max(g.notes) for o,g in zip(a,events)) for a in answers])
            score-=1.50*((match>=i-1)[:,None]&(notes==max(events[i].notes)))
        if context.last and i<len(context.last.response):
            score-=.59*(notes==max(context.last.response[i].notes))
        if anchor is not None:
            since=np.array([sum(v.pitch==anchor for v in a[-4:]) for a in answers])
            pedal=notes==anchor
            fit=np.exp(-.5*(np.mod(pos/pedal_rate+.5,1.)-.5)**2/.048)
            response=.9+1.7*fit+.73*accent+1.47*(since==0)-1.3*(since>=2)
            response+=(step%3==0)*.61
            freedom=np.clip((contour-anchor-3.)/5.,0.,1.)
            score+=pedal*response[:,None]*min(1.,pedal_ratio/.45)*(1.-.41*freedom[:,None])
            score+=.91*pedal*(prev[:,None]==anchor)*((step%4!=1)&(since<2))[:,None]
            score+=1.61*((prev==anchor)&(since>=2))[:,None]*(notes-anchor>=4)*supported
            score+=.31*(np.abs(notes-anchor)<=7)
            score-=1.32*pedal*((since>=1)&(freedom>.58))[:,None]
            score+=1.63*freedom[:,None]*(np.abs(notes-contour[:,None])<2.4)
            if i>2:
                maximum=np.array([max(g.pitch for g in a) for a in answers])
                score+=1.75*((maximum-anchor<.69*arc.span)&(progress>.42)&(progress<.86))[:,None]*(
                         notes-anchor>=.63*arc.span[:,None])*supported
            if not intent.support:guide.ground(score,notes,prev,pos,answers,known,supported)
        score+=.36*surprise*(abs(diff)>=3)*(abs(diff)<=8)
        valid_pitch=(notes>=pitch_floor)&(notes<=pitch_ceil)
        # Out-of-register first notes can be farther than the relative head range.
        mask=~valid_pitch.any(1)
        valid_pitch[mask]=(notes[mask]>=40)&(notes[mask]<=85)
        score=np.where(valid_pitch,score,-1.e5)
        pid=_pick(score,rng,.72 if surprise else .60)
        pitches=notes[step,pid]
        pitches=np.where(closing,goal,pitches)
        strokes=np.zeros(n,dtype=bool)
        if chordal or intent.support:
            # Each strum is one gesture, interleaved with picked voices and rests.
            boundary=(i==0)|(np.array([not a or a[-1].harm!=v for a,v in zip(answers,current)]))
            flow=np.exp(heads['strings'][:,2:]).sum(1)
            strokes=closing|boundary|(rng.random(n)<(.186+.26*intent.intensity+.20*flow+.12*accent+.19*bulk))
            if role=='groove':
                # A left-hand release or a departure from the pulse can be
                # the motif itself. Retain the weight of a collective attack.
                strokes|=(spacing>.83*pace)&((step%3!=2)|(accent<.5))
            if playtime is not None:
                strokes|=shaped&(playtime.width[:,idx]>2.91)
            if mode=='space':
                sparse=rng.random(n)<(.40+.23*accent)
                strokes&=closing|boundary|sparse|~last_stroke
            if len(events)<3:strokes=closing|((step%3==1)&(i==0))
            if intent.support:strokes=boundary|closing
            elif pattern.contrast>.35:
                pickup=guide.rise(pos)
                strokes|=(pickup>.51)&((step%3!=0)|last_stroke)
        elif intent.strummed and i>0:
            strokes=closing&((step%3)!=2)
        # Pitched fills inside a held chord tend to take a different string.
        if chordal:
            for j in range(n):
                if strokes[j]:continue
                if pitches[j]%12 not in current[j].notes and rng.random()<.66:
                    allowed=np.arange(max(40,pitches[j]-4),min(86,pitches[j]+5))
                    can=allowed[np.isin(allowed%12,current[j].notes)]
                    if len(can):pitches[j]=can[np.argmin(abs(can-pitches[j])+3.2*(can==prev[j]))]
        levels=(np.exp(heads['energy'])@ENERGY)
        chosen_energy=ENERGY[_pick(heads['energy'],rng,.62)]
        dynamics=(.41*levels+.24*chosen_energy+.35*np.clip(power,.52,1.54))
        dynamics*=.81+.21*crest+.135*accent-.11*closing
        dynamics*=np.asarray(f.accent)[np.floor(pos+.02).astype('i')%f.meter]**.55
        dynamics*=np.clip(1.+.72*arc.strength*emphasis,.70,1.36)
        dynamics*=1.+np.clip((dynamics-1.)*.35,-.16,.15)
        delay=np.exp(heads['timing'])@TIMES
        gate_net=np.exp(heads['gate'])@DUR
        ring=np.clip(.52*gate_net+.34*f.gate+.14*intent.ringing,.29,1.20)
        ring+=.058*crest-.045*(1.-accent)
        if f.gate<.69:ring=.51*ring+.49*f.gate
        if intent.detached>.20:
            # Reconcile learned legato with the actual fraction of stopped
            # strings. A short attack and a sustained note can share one beat.
            stop_chance=np.clip(intent.detached+.18*(1-accent)-.10*accent,.1,.91)
            short=rng.random(n)<stop_chance
            gate=np.clip(f.gate,.29,.84)
            ring=np.where(short,np.minimum(ring,np.maximum(.31,.70*gate)+.037*crest),
                          np.clip(ring,.58,1.))
            if anchor is not None:
                ring=np.where(pitches==anchor,np.minimum(ring,.60),ring)
        if intent.support:ring*=.84
        if playtime is not None:
            projected=playtime.gates[:,idx]
            ring=np.where(shaped&~closing,np.clip(.11*ring+.89*projected,.083,1.21),ring)
            raw=playtime.power[:,idx]
            dynamics=np.where(shaped,np.clip(raw**.75*dynamics**.54,.35,1.66),dynamics)
        direction=np.exp(heads['sweep'][:,1])*.46+.44*(accent<.23)+.075
        up=rng.random(n)<direction
        up&=~closing&(i>0)
        if pattern.contrast>.35 and i>0 and not intent.support:
            light=guide.rise(pos)>.41
            alternate=np.array([not a[-1].up if a else True for a in answers])
            up=np.where(light&last_stroke,alternate,up)
            dynamics*=np.where(light,.85+.11*accent,1.)
        batch=[]
        for j in range(n):
            harm=current[j];strong=bool(strokes[j]);pitch=int(pitches[j])
            event=Movement(float(pos[j]),float(spacing[j]),pitch,harm,strong,float(dynamics[j]),
                         float(ring[j]),float(delay[j]),bool(up[j]),float(accent[j]),bool(closing[j]),bool(shaped[j]))
            if active[j]:
                if not closing[j]:
                    likelihood=float(heads['motion'][j,pid[j]]+heads['spacing'][j,gid[j]])
                    rankings[j]+=.078*likelihood
                answers[j].append(event)
            if strong:
                # Aggregate the harmonic gesture for recurrence. Individual
                # string assignment is a separate constrained optimization.
                tones=sorted(pitch-((pitch-a)%12) for a in harm.notes)
            else:tones=[pitch]
            batch.append(vector(tones,prev[j],key.tonic,key.minor,gap[j],spacing[j]*ring[j],dynamics[j],
                           pos[j],f.local,bool(up[j]) if strong else None,
                           harm.root if strong else -1,harm.quality if strong else '',chordal))
        active=active&~closing
        if not active.any():break
        previous_interval=pitches-prev
        prev=pitches
        gap=spacing
        pos+=spacing
        h,z=net.step(np.array(batch,'f'),h)
        last_stroke=strokes
    from . import partner
    answers,proposal=partner.develop(answers,events,intent,context,pitch_floor,pitch_ceil,seed,arc)
    answers,critique,redrawn=weave(answers,events,intent,context,pitch_floor,pitch_ceil,seed,
                                  proposal[-1] if proposal is not None else None)
    appraisal=None
    if proposal is not None:
        route,appraisal=partner.grade(answers,proposal)
    for j,row in enumerate(answers):
        rankings[j]/=max(1,len(row))
        rankings[j]+=merit(row,events,intent,context,pace)
        rankings[j]+=arc.grade(j,row,anchor)
        if not intent.support:rankings[j]+=guide.assess(row)
    rankings+=.27*np.clip(critique-np.mean(critique),-1.4,1.4)
    if appraisal is not None:rankings+=route
    related=relationship.judge(events,intent,context,answers)
    # A real continuation is useful evidence for development of a theme,
    # but a reply can also be surprising. Cap influence at both extremes.
    agreement=np.tanh((related-np.median(related))*.60)
    amount=.34 if role in ('counterline','invite','develop') else .59
    if role=='listen-back' or pattern.weight>.55:amount*=.73
    rankings+=amount*agreement
    if playtime is not None:
        target=playtime.flow
        for j,row in enumerate(answers):
            if not shaped[j] and len(row)>2:
                current=breathing.signature(np.array([m.gap for m in row[:-1]])*intent.pulse,
                           [m.ring for m in row[:-1]],[m.level for m in row])
                playtime.quality[j]=-np.abs(current-target)@np.array(
                    [1.18,.31,.91,.71,.26,.27,.54,.27,.31,.76])
            elif not shaped[j]:playtime.quality[j]=-1.8
        weight=.77 if intent.role in ('develop','counterline') else .93
        rankings+=weight*(playtime.quality+shaped*.31)
        from .inflection import learn
        timing=learn(events,intent)
        if timing:
            for j,row in enumerate(answers):
                rankings[j]+=(1.43 if mode=='answer' else .83)*timing.judge([m.gap for m in row[:-1]])
    # Re-rank the *sounding* register of the nearest contenders after
    # fingering. On a guitar a root choice need not be the melodic top.
    from . import fingers,countervoice
    hand=fingers.measured(events,intent)
    physical=None
    if hand or intent.strummed or intent.support:
        from .player import fingering,held_positions
        shortlist=np.argsort(-rankings)[:4]
        candidates=[answers[j] for j in shortlist]
        if hand:
            width,bass=countervoice.infer(events,candidates,intent.pulse)
        costs=[];audible=[]
        for k,(j,row) in enumerate(zip(shortlist,candidates)):
            if hand:
                route,price=fingers.place(row,hand,width[k],bass[k],intent,events)
            else:
                instrument_rng=np.random.default_rng([2533,int(seed),context.count,int(j)])
                route=held_positions(row,events,fingering(row,intent,events,instrument_rng),intent,instrument_rng)
                price=.0
            top=np.array([max(n for _,n in shape) for shape in route])
            effort=np.mean(np.maximum(.0,abs(np.diff(top))-7.)) if len(top)>1 else .0
            width_cost=float(np.mean(abs(top-[p.pitch for p in row])))
            costs.append(.20*price+.34*effort+.049*width_cost)
            line=[replace(m,voicing=shape,pitch=int(p),stroke=len(shape)>=3,
                            up=None if hand or len(shape)<3 else m.up)
                    for m,p,shape in zip(row,top,route)]
            audible.append(line)
        next_score=relationship.judge(events,intent,context,audible)
        judged=rankings[shortlist]-.59*np.asarray(costs)+.47*np.tanh(.56*(next_score-related[shortlist]))
        choice=int(np.argmax(judged))
        best=int(shortlist[choice])
        answers[best]=audible[choice]
        physical=dict(candidates=shortlist.tolist(),choice=choice,cost=np.round(costs,4).tolist(),
            evaluated=np.round(judged,4).tolist(),sounding=np.round(next_score,4).tolist(),
            bass_model=countervoice.MODEL if hand else None)
        if hand:style='fingerstyle'
    else:best=int(np.argmax(rankings))
    return answers[best],dict(proposed=len(answers),selected=best,style=style,
               fingering=physical,phrase_model=appraisal,
               phrase_timing=playtime.describe(best) if playtime else None,
               revised=redrawn[best],context_scores=np.round(critique,4).tolist(),arc=arc.report(best),
               modeled_beats=round(length,3),harmonies=[v.name for v in paths[best]],
               shape_costs=np.round(rankings,4).tolist(),figure=pattern.describe(),
               continuation_scores=np.round(related,3).tolist())

def merit(row,call,intent,context,pace):
    notes=np.asarray([m.pitch for m in row])
    pitch=np.diff(notes)
    gaps=np.asarray([m.gap for m in row])
    orig=np.asarray([max(g.notes) for g in call])
    motif=np.asarray(intent.theme.contour)
    k=min(len(motif),len(pitch))
    n=min(len(notes),len(orig))
    reward=.0
    if k:
        d=abs(np.sign(motif[:k])-np.sign(pitch[:k]))
        reward+=.64*max(float((1.-d*.5).mean()),.72*float((d*.5).mean()))
        if k>=3 and np.array_equal(motif[:k],pitch[:k]):reward-=.81
    if n>=2 and np.all(notes[:n]==orig[:n]):reward-=2.6
    if n>=4 and np.all(np.diff(notes[:n])==np.diff(orig[:n])):reward-=2.
    if len(pitch)>1:
        pedals=0.
        if intent.pedal is not None:
            pedals=((notes[1:]==intent.pedal)|(notes[:-1]==intent.pedal)).astype(float)
        reward-=.13*np.mean(np.abs(pitch)*(1.-.65*pedals))
        if len(pitch)>3:
            stair=np.lib.stride_tricks.sliding_window_view(pitch,4)
            reward-=.59*np.sum((stair>0).all(1)|(stair<0).all(1))
        reward-=.36*np.mean(abs(pitch)>6)
        reward-=.52*np.mean(pitch==0)
        reward-=.52*float(np.max(abs(pitch)*(1.-.57*pedals))>=9)
        reward+=.66*min(1.,np.ptp(notes)/max(4.,.63*intent.span))
        reward+=.18*np.mean(abs(pitch)<=2)
        if len(row)>=4:
            reward-=.45*(len(set(notes))<=2)
            reward-=.84*(len(set(gaps[:-1]))<=1)
            reward-=.78*max(0.,max(Counter(gaps).values())/len(gaps)-.67)
            reward+=.26*float(np.sign(pitch[0])!=np.sign(pitch[-1]))
            reward-=1.02*(pitch[-1]==0 and not row[-1].stroke)
            reward-=.79*(pitch[0]==0 and not row[0].stroke)
        if len(row)>=6:
            duos=Counter(zip(notes[:-1],notes[1:]))
            reward-=.44*max(0,max(duos.values())-2)
            reward-=.87*float(len(set(notes))<3)
        if intent.pedal is not None:
            fraction=float((notes==intent.pedal).mean())
            goal=float((orig==intent.pedal).mean())
            reward+=.81*(fraction>.18)-2.15*abs(fraction-min(.44,goal))
            reward+=.34*(max(notes)-intent.pedal>=5)
    rhythm=np.median(gaps)
    reward-=(.21 if row[0].shaped else .65)*abs(math.log(max(.05,rhythm)/pace))
    reward-=.96*max(0.,len(row)/max(len(call),3)-1.16)
    if len(row)>=3:reward-=.53*float(abs(notes[-1]-notes[-2])>=7)
    if intent.strummed and len(row)>4:
        strokes=sum(m.stroke for m in row)
        if not strokes:reward-=.45
    if intent.strummed and len(row)>=3 and all(m.stroke for m in row):
        if len(set(m.harm for m in row))==1:reward-=2.66
    if len(notes)>=6 and intent.span>7. and not intent.strummed:
        reward-=.19*max(0.,min(11.,intent.span*.76)-np.ptp(notes))
    if intent.strummed and len(call)<=4:
        count=sum(m.stroke for m in row)
        if count==len(row) and len({m.harm for m in row})==1:reward-=2.45
        if count and count<len(row):reward+=.34
        if len(row)==len(call) and all(g.root==m.harm.root and m.stroke for g,m in zip(call,row)):
            reward-=1.18
        if count and len(row)>2 and intent.detached>.48:
            reward+=.31*float(any(m.gap>=1.38 for m in row[:-1]))
    if intent.role=='groove':
        beats=np.asarray([m.pos for m in row])
        strokes=np.asarray([m.stroke for m in row])
        rhythm=np.asarray(intent.feel.units)
        articulation=np.array([m.ring for m in row])[:-1]
        # Compare accent *relations*, not exact onset locations. A response
        # may put the same catch on a different beat or over a new harmony.
        off=np.minimum(beats%1,1-beats%1)
        weak=np.minimum(np.cumsum(rhythm)%1,1-np.cumsum(rhythm)%1)
        if np.any(weak>.29):
            reward+=.89*float(np.any(strokes & (off>.29)))-.56*(not (off>.29).any())
        reward-=2.26*max(.0,min(.84,intent.chord_width/6.)-strokes.mean())
        reward+=.38*float(len({m.harm for m in row if m.stroke})>=2)
        reward-=.73*abs(math.log(len(row)/len(call)))
        if len(articulation)>1:
            reward+=.55*min(.76,np.ptp(articulation))
            reward-=.55*int(np.allclose(rhythm,gaps[:-1]) if len(rhythm)==len(gaps)-1 else False)
    for old in context.turns[-5:]:
        prior=np.array([max(g.notes) for g in old.response])
        j=min(len(notes),len(prior),7)
        if j>=2:reward-=.83*float(np.mean(prior[:j]==notes[:j])>.7)
        if j>=4:reward-=1.26*float(np.all(np.diff(prior[:j])==np.diff(notes[:j])))
    return float(reward)
