"""Match changing pitch to a left-hand gesture or to an actual new attack."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy import ndimage,signal
from .strings import TUNING,pick_string
from .flight import trace,H,R
from .articulator import classify,CATEGORIES

NAME='action_1'
LOOK={name:k for k,name in enumerate(CATEGORIES)}
def post(p,key):return float(p[LOOK[key]])

def pitched(c,root,limit=4.85):
    ok=c.stable()&(np.abs(c.pitch-root)<limit)
    return np.where(ok)[0]

def mapped(c,root,s,duration):
    indices=pitched(c,root,7.9)
    if len(indices)<6:return ()
    tm=np.arange(0,max(2,round(duration*R/H)),2)
    z=np.interp(tm,indices,c.pitch[indices])-root
    z=ndimage.gaussian_filter1d(z,.76)
    return ((int(s),tuple((round(float(t*H/R),5),round(float(p),4)) for t,p in zip(tm,z))),)

def attack(curve,t):
    center=round(t*R/H)
    region=slice(max(center-5,0),center+6)
    energy=curve.rms[region]
    if len(energy)<5:return .0,100.
    flux=curve.rise[region,1:].sum(1)/np.sqrt(energy+1.e-6)
    return float(min(energy)/max(1.e-6,max(energy))),float(max(flux))

def correct_register(g,c):
    """Correct a spurious low octave only with sustained, harmonic evidence."""
    v=c.stable()
    if v.sum()<7 or len(g.notes)!=1:return g
    p=g.notes[0]
    m=int(round(float(np.median(c.pitch[v]))))
    if m-p not in (12,24) or not 40<=m<=86:return g
    near=v&(abs(c.pitch-m)<.33)
    if near.sum()<max(6,.60*v.sum()) or np.mean(c.clarity[near])<.72:return g
    if np.median(c.partial[near,0])<.156:return g
    return replace(g,strings=((int(pick_string(m)),m),),pitch_paths=(),articulation='pick')

def link_string(g,h):
    p=g.notes[0];q=h.notes[0]
    ids=[s for s,n in enumerate(TUNING) if n<=min(p,q) and max(p,q)<=n+22]
    if not ids:return None
    return min(ids,key=lambda k:abs(k-g.strings[0][0])+abs(k-h.strings[0][0])+
                                          .13*(min(p,q)-TUNING[k]))

def settle(g,c,p):
    """Estimate one gesture without erasing the onset when motion is uncertain."""
    root=g.notes[0];s=g.strings[0][0]
    ids=pitched(c,root)
    if len(ids)<6:
        if g.articulation in ('bend-like','vibrato-like','slide-like'):
            return replace(g,articulation='pick',pitch_paths=())
        return g
    pitches=c.pitch[ids]
    stable=len(ids)/max(1,len(c.pitch))
    quant=float(np.ptp(np.percentile(pitches,[7,93])))
    when=g.articulation
    confidence=.0
    paths=g.pitch_paths
    if when in ('bend-like','slide-like','vibrato-like'):
        when='pick';paths=()
    if stable>.49 and quant>.51 and max(post(p,'slide'),post(p,'bend'))>.56 and g.duration>.165:
        bend=post(p,'bend')>post(p,'slide')
        # A bend must pass through the space between two frets.
        glide=np.abs(pitches-np.rint(pitches))>.193
        if glide.sum()>=4:
            when='bend-like' if bend else 'slide-like'
            confidence=max(post(p,'bend'),post(p,'slide'))
            paths=mapped(c,root,s,g.duration)
    elif stable>.48 and .095<quant<1.25 and post(p,'vibrato')>.69 and g.duration>.295:
        y=ndimage.gaussian_filter1d(pitches,1.45)
        peaks=signal.find_peaks(y,prominence=.085,distance=13)[0]
        if len(peaks)>=2:
            when='vibrato-like';confidence=post(p,'vibrato')
            paths=mapped(c,root,s,g.duration)
    if when=='pick':
        if g.duration<.37 and post(p,'palm-mute')>.77:when='palm-mute'
        elif g.duration<.43 and post(p,'staccato')>.55:when='staccato'
        elif root>=52 and post(p,'harmonic')>.92 and g.duration>.29:when='harmonic'
        elif post(p,'trill')>.86 and g.duration>.36 and 1.02<quant<4.2:when='trill'
        elif post(p,'tremolo')>.85 and g.duration>.36:when='tremolo'
        if when!='pick':confidence=post(p,when)
    return replace(g,articulation=when,pitch_paths=paths,technique_confidence=confidence)

def refine(samples,events):
    monophonic=[j for j,g in enumerate(events) if len(g.notes)==1 and g.duration>.055]
    if not monophonic:return events,[]
    curve=trace(samples)
    notes=list(events)
    def part(g):
        return curve.section(g.t,g.t+min(g.duration,1.44))
    pending={}
    for j in monophonic:
        g=notes[j]=correct_register(notes[j],part(notes[j]))
        pending[j]=curve.section(g.t-.005,min(g.t+g.duration+.034,g.t+1.438))
    pairs=[]
    for j in monophonic:
        if j+1 not in pending:continue
        g,h=notes[j:j+2]
        step=h.notes[0]-g.notes[0]
        gap=h.t-g.t
        if not 0<abs(step)<=7 or gap>1.11 or gap-g.duration>.065:continue
        floor,flux=attack(curve,h.t)
        if floor<.235 or flux>180.:continue
        pending[(j,j+1)]=curve.section(g.t,min(g.t+1.44,h.t+min(h.duration,.78)))
        pairs.append((j,floor,flux))
    scores={}
    keys=list(pending)
    for t in range(0,len(keys),28):
        ids=keys[t:t+28]
        scores.update(zip(ids,classify([pending[k] for k in ids],NAME)))
    for j in monophonic:notes[j]=settle(notes[j],part(notes[j]),scores[j])
    remove=set()
    joins=[]
    for j,floor,flux in pairs:
        if j in remove:continue
        g,h=notes[j:j+2]
        seq=pending[(j,j+1)]
        p=scores[(j,j+1)]
        s=link_string(g,h)
        if s is None:continue
        root=g.notes[0]
        step=h.notes[0]-root
        supported=pitched(seq,root,abs(step)+1.4)
        if len(supported)<.51*len(seq):continue
        t=round((h.t-g.t)*R/H)
        around=supported[abs(supported-t)<18]
        if len(around)<7:continue
        track=seq.pitch[around]
        start=(seq.pitch[supported[:8]]-root)
        if np.median(abs(start))>.55:continue
        passed=int(np.sum(abs(track-np.rint(track))>.215))
        bend=post(p,'bend')
        slide=post(p,'slide')
        confident_bend=(bend>.65 or (g.articulation=='bend-like' and bend>.40))
        # The left hand is in motion, with no fresh broadband pick attack.
        continuous=floor>.54 and flux<65. and passed>=4
        if continuous and confident_bend and abs(step)<=3 and bend>=slide:
            duration=float(h.t-g.t+h.duration)
            paths=mapped(curve.section(g.t,g.t+duration),root,s,duration)
            if not paths:continue
            notes[j]=replace(g,strings=((s,root),),articulation='bend-like',duration=duration,
                             pitch_paths=paths,technique_confidence=bend)
            remove.add(j+1);joins.append(dict(start=round(h.t,4),kind='bend-continuation'))
        else:
            action='hammer' if step>0 else 'pull-off'
            strength=post(p,action)
            if slide>.64 and floor>.39 and flux<99. and (passed>=3 or abs(step)>1):
                action='slide-like';strength=slide
            elif not (strength>.65 and abs(step)<=4 and floor>.36 and flux<126.):
                continue
            if g.linked and g.strings[0][0]!=s:continue
            paths=mapped(curve.section(h.t,h.t+h.duration),h.notes[0],s,h.duration)
            notes[j]=replace(g,strings=((s,root),),pitch_paths=(),articulation=(
                       'pick' if g.articulation in ('bend-like','slide-like') else g.articulation))
            notes[j+1]=replace(h,strings=((s,h.notes[0]),),linked=True,articulation=action,
                               technique_confidence=strength,pitch_paths=paths)
    out=[]
    for j,g in enumerate(notes):
        if j not in remove:out.append(replace(g,source=len(out)))
    return out,joins
