"""Harmonic response and expressive timing over a learned guitar gesture model.

Predict one hand action at a time. The model supplies conditional likelihoods
for spacing, melodic motion, texture, gate, accent and sweep direction. Physical
and harmonic constraints limit the actions to ones the current guitar can play.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import numpy as np
from scipy.special import softmax

from .events import Touch
from .strumming import connect
from .phrase_net import GAPS, GATES, LEVELS, encode, musician
from .strings import INTERVALS, NAMES, TUNING, pick_string, shapes

MODES = ('answer','space','develop')


@dataclass(frozen=True)
class Plan:
    gestures: list[Touch]
    beat: float
    tonic: int
    minor: bool
    backing: bool
    mode: str
    seed: int

    @property
    def key(self):
        return NAMES[self.tonic]+('m' if self.minor else '')


def pulse(events):
    """Estimate a pulse with a soft preference for a playable quarter note."""
    if len(events)<2:
        return min(.69,max(.405, events[0].duration*.58))
    t = np.array([g.t for g in events])
    intervals = np.diff(t)
    intervals = intervals[(intervals>=.067)&(intervals<2.5)]
    if not len(intervals):
        return .54
    beats = np.arange(.315,.852,.0025)
    ratios = intervals[:,None,None] / beats[:,None]
    units = np.array([.25,1/3,.5,2/3,.75,1.,1.25,1.5,2.,2.5,3.,4.])
    cost = np.array([.06,.095,.018,.06,.055,0.,.07,.04,.023,.125,.075,.07])
    penalties = np.minimum(.23, (abs(ratios-units)+cost).min(2)).mean(0)
    regularity = abs((t[:,None]-t[0])/beats*2-np.round((t[:,None]-t[0])/beats*2)).mean(0)
    rank = penalties+.057*regularity+.075*abs(beats-.54)
    return round(float(beats[rank.argmin()]),4)


def tonality(events):
    profile = np.zeros(12)
    for i,g in enumerate(events):
        weight = np.clip(g.duration,.11,.90)**.5 * g.gain
        for p in set(n%12 for n in g.notes):
            profile[p] += weight
        if g.root>=0:
            profile[g.root] += .75*weight
    profile /= max(profile.sum(),1.e-7)
    first = events[0].root if events[0].root>=0 else events[0].notes[0]%12
    last = events[-1].root if events[-1].root>=0 else events[-1].notes[0]%12
    options = []
    for tonic in range(12):
        for minor in (False,True):
            scale = {0,2,3,5,7,8,10} if minor else {0,2,4,5,7,9,11}
            triad = {0,3 if minor else 4,7}
            val = sum(v*(1. if i in triad else .64 if i in scale else -.93)
                      for i,v in enumerate(np.roll(profile,-tonic)))
            val += .18*(tonic==first)+.14*(tonic==last)
            for g in events:
                if g.root==tonic and g.quality in ('','m','m7','maj7','7'):
                    val += (.34 if (g.quality in ('m','m7'))==minor else -.42)/len(events)
            options.append((round(float(val),5),tonic,minor))
    _, key, minor = max(options,key=lambda row:row[0])
    return key,minor


def _draw(scores,rng,temp=.78):
    noise = rng.gumbel(size=len(scores))
    return int(np.argmax(scores+temp*noise))


def _context(events,beat,backing):
    model=musician()
    state=pred=None
    for i,g in enumerate(events):
        prev = events[i-1] if i else None
        x=encode(g,prev,beat,(g.t-events[0].t)/beat,backing)
        state,pred = model.step(x,state)
    return state,pred


def _rhythm(pred, beat, cursor, end, typical, mode, varied, rng):
    """Choose time until the next motion, allowing an answer to leave space."""
    typical = np.clip(typical, .24, 1.)
    aim = typical*{'answer':.92,'space':1.42,'develop':.68}[mode]
    score = .50*pred[0] - 2.65*abs(np.log(GAPS/aim))
    # Penalize over-regularity, but retain strong beats and allow anticipations.
    if not varied and cursor>0:
        score -= (abs(GAPS-typical)<.10)*2.9
    score += .36*(abs(np.round(cursor+GAPS)-cursor-GAPS)<.015)
    score -= np.isin(np.arange(len(GAPS)),[0,2,4,7,10])*1.65
    score -= (abs(GAPS*2-np.round(GAPS*2))>.04)*(.98 if typical>=.5 else .12)
    valid = (GAPS*beat>=.105)&(GAPS<=min(2.,end-cursor))
    wanted = end-cursor
    score += .85*(abs(wanted-GAPS)<.065)
    score -= 2.0*((wanted-GAPS<.225)&(wanted-GAPS>.04))
    score = np.where(valid,score,-1.e6)
    if not valid.any():
        return float(wanted)
    return float(GAPS[_draw(score,rng,.70)])


def _harmonies(events,key):
    chords = [g for g in events if len(g.notes)>=3]
    if not chords:
        return []
    groups = []
    for g in chords:
        if not groups or (g.root,g.quality)!=(groups[-1].root,groups[-1].quality) or (g.root<0 and g.notes!=groups[-1].notes):
            groups.append(g)
    if len(groups)==1:
        return groups
    # Pick up the unresolved part of the call and work back toward home.
    cadence = next((g for g in chords if g.root==key),groups[0])
    path = list(reversed(groups))
    if path[-1].root!=cadence.root:
        path.append(cadence)
    if len(path)>7:
        path = path[:5]+path[-2:]
    return path


def _suspend(src, mode):
    """A one-fret upper-neighbour ornament, when the same finger can move."""
    if src.quality not in ('','m') or src.root<0 or src.articulation=='moving-chord':
        return src
    third = 3 if src.quality=='m' else 4
    for to in ([5,2] if third==4 else [2,5]):
        voiced=[]
        for s,n in src.strings:
            p = n+(to-third) if (n-src.root)%12==third else n
            if not 0<=p-TUNING[s]<=21:
                break
            voiced.append((s,p))
        else:
            fingers = [p-TUNING[s] for s,p in voiced if p>TUNING[s]]
            if len(fingers)<=4 and (not fingers or max(fingers)-min(fingers)<=4):
                return replace(src,strings=tuple(voiced),quality='sus4' if to==5 else 'sus2')
    return src


def _chord(events,path,cursor,span,previous,pred,rng,mode,i,terminal):
    pos = min(len(path)-1, int((cursor+.12)/span*len(path))) if not terminal else len(path)-1
    src = path[pos]
    if len(path)==1 and not terminal and i>0 and (cursor/span>=.5 or len(events)==1) and previous.quality==src.quality:
        src = _suspend(src,mode)
    fractional = cursor%1.
    offbeat = .24<=fractional<=.78
    # Blend the learned picking pattern with the hand's metrical motion.
    up_score = .57*(pred[5][1]-pred[5][0])+(1.46 if offbeat else -1.05)
    if i and previous.up:
        up_score -= 2.2
    if i and previous.root==src.root:
        up_score += -.50 if previous.up else .46
    if previous.root != src.root:
        up_score -= .84
    up = bool(up_score + rng.logistic(scale=.57)>0)
    if terminal or i==0:
        up=False
    if len(events)==1:
        up = events[0].up if i==0 or terminal else not events[0].up
    matches = [g for g in events if g.root==src.root and g.quality==src.quality and g.multi and (g.root>=0 or g.notes==src.notes)]
    if matches:
        def cost(g):
            amount = (pred[2][len(g.strings)-1]-.21*abs(len(g.strings)-len(src.strings)))
            return (1.35*(g.up==up) + .27*amount + .47*(g.source!=previous.source)
                    + .36*g.gain*(1 if not offbeat else -1) + rng.normal(0,.11))
        src = max(matches,key=cost)
    return src,up


def _melodic_range(events, key, minor, mode):
    all_notes = [n for g in events for n in g.notes]
    lo,hi = min(all_notes),max(all_notes)
    slack = 4 if mode=='develop' else 3
    if hi-lo<5:
        slack = 5
    pcs = {(key+i)%12 for i in ((0,3,5,7,10) if minor else (0,2,4,7,9))}
    pcs |= {n%12 for n in all_notes}
    return np.array([n for n in range(max(40,lo-slack), min(88,hi+slack)+1) if n%12 in pcs],int)


def _melody(events, pitches, key, minor, i, prev, pred, rng, mode, terminal, generated):
    source = [g for g in events if not g.multi] or events
    gesture = source[-1-(i%len(source))]
    target = pitches
    jump = target-prev.notes[-1]
    code = np.clip(jump+12,0,24)
    weight = .79*pred[1][code].astype(float)
    bass = min(min(e.notes) for e in events)
    high = max(max(e.notes) for e in events)
    live = np.array([n for e in events for n in e.notes])
    # Re-use the call's register and leaps while taking a different contour.
    distance = np.min(abs(target[:,None]-live),axis=1)
    weight -= .16*distance
    weight -= 1.6*(jump==0)
    if len(events)>1:
        aim = int(gesture.notes[-1])
        weight -= np.minimum(.65,.08*abs(target-aim))
        if i==0:
            weight -= 1.15*(target==events[0].notes[-1])
        if i and i<len(events):
            d = events[i].notes[-1]-events[i-1].notes[-1]
            weight += .60*(np.sign(jump)==-np.sign(d))
            if abs(d)>=10 and high-bass>=12:
                weight += 1.25*((abs(jump)>=7)&(abs(jump)<=abs(d)+4))
    weight -= np.maximum(0.,abs(jump)-9)*(.03 if high-bass>=12 else .21)
    weight += .36*((target-key)%12==7)
    if len(generated)>1 and abs(prev.notes[-1]-generated[-2].notes[-1])>=10:
        weight -= (abs(jump)>9)*1.65
    if len(generated)>=2:
        weight -= .92*(target==generated[-2].notes[-1])
    if terminal:
        grade = (target-key)%12
        weight += 6.1*(grade==0)+1.95*(grade==7)+1.3*(grade==(3 if minor else 4))
        weight -= .06*abs(target-np.median(live))
    n = int(target[_draw(weight,rng,.61)])
    # Articulation is transferred once as an expressive accent. Surrounding
    # notes use the same instrument with a stable pitch or a short release.
    expressives = [g for g in source if g.articulation in ('bend-like','slide-like','vibrato-like')]
    expressive = bool(expressives and (i==0 or (i==4 and mode=='develop' and not terminal)))
    if expressive:
        def movement(g):
            if g.pitch_paths and g.pitch_paths[0][1]:
                values=np.asarray(g.pitch_paths[0][1])
                # Ignore an unpitched release. A quick shift followed by a
                # fretted plateau can land on the target of this melodic turn.
                t=values[:,0]
                end=min(.86,t[-1]*.96) if g.articulation=='slide-like' else t[-1]*.90
                region=values[(t>=end*.75)&(t<=end),1]
                return int(round(float(np.median(region)))) if len(region) else 0
            return 0
        gesture=min(expressives,key=lambda g:abs(g.notes[-1]+movement(g)-n)+.55*(g.gain<.5))
        drift=movement(gesture)
        if len(source)==1:
            n=gesture.notes[-1]
        if 0<abs(drift)<=7 and 40<=n-drift<=88:
            n-=drift
        if abs(n-gesture.notes[-1])>5 and len(source)>1:
            expressive=False
    if not expressive:
        gesture = min(source,key=lambda g: abs(g.notes[-1]-n)+.8*(g.articulation!='pick'))
    s = pick_string(n,prev.strings[-1])
    # Retain a double stop as a single gesture with both trajectories.
    if len(gesture.strings)==2 and (i==0 or terminal or len(source)==1):
        shift=n-gesture.notes[-1]
        voiced=tuple((s,p+shift) for s,p in gesture.strings)
        if any(p<TUNING[s] or p>TUNING[s]+22 for s,p in voiced):
            voiced=gesture.strings
        if len(source)==1 and terminal:
            voiced = gesture.strings
        if i and gesture.articulation=='moving-pair':
            return replace(gesture,strings=voiced,articulation='double',pitch_paths=()),None
        return replace(gesture,strings=voiced),None
    return replace(gesture,strings=((s,n),),quality='',root=-1,
                   articulation=gesture.articulation if expressive else 'pick',
                   pitch_paths=tuple((s,curve) for _,curve in gesture.pitch_paths) if expressive else ()),None


def compose(events, mode='answer', seed=0):
    if not events:
        raise ValueError("未检测到清晰的吉他起音，请检查输入音量或缩短前面的静音。")
    if mode not in MODES:
        raise ValueError("未知接句方式")
    beat = pulse(events)
    key,minor = tonality(events)
    backing = sum(len(g.notes)>=3 for g in events) >= .52*len(events)
    tempo = np.diff([g.t for g in events])
    interval = float(np.median(tempo))/beat if len(tempo) else 1.
    breathing = not backing and len(tempo)>=3 and max(tempo)>max(.72,2.2*np.median(tempo))
    if breathing:
        interval=max(interval,.85*np.mean(tempo)/beat)
    regular = np.clip(interval, .25, 1.25)
    typical = float(GAPS[np.abs(GAPS-regular).argmin()])
    path = _harmonies(events,key)
    target = (events[-1].t-events[0].t)/beat+min(1.25,max(.54,events[-1].duration/beat))
    if len(events)==1:
        target = 3.5 if backing else 3.25
    target *= {'answer':1.,'space':.80,'develop':1.25}[mode]
    length = float(np.clip(round(target*2)*.5, 2.75 if len(events)==1 else 3., 16.))
    # Reserve final time for ringing strings. Never require a one-to-one reply.
    stop = max(1.25, length-max(.70,typical))
    if len(events)<=2:
        stop = max(stop,2.)
    rng = np.random.default_rng(seed)
    state,pred = _context(events,beat,backing)
    pitch_options = _melodic_range(events,key,minor,mode)
    chosen = []
    break_after = []
    if breathing:
        for j,dt in enumerate(tempo):
            if dt>max(.65,1.94*np.median(tempo)):
                place=(events[j].t-events[0].t)/beat
                break_after.append((min(.8*stop,place+.32),min(2.5,dt*.87/beat)))
    cursor=0.
    varied=False
    previous=events[-1]
    decorated = False
    quiet = 0
    # Follow a change between picking and strumming as a phrase-level gesture.
    # Isolated chord punctuations and double stops should survive a mixed call.
    singles=[g for g in events if len(g.notes)==1]
    pairs=[g for g in events if len(g.notes)==2]
    strokes=[g for g in events if len(g.notes)>=3]
    mixed=bool(strokes and (singles or pairs) and len(strokes)<.87*len(events))
    for i in range(36):
        terminal = cursor>=stop-.105 or i==35
        chord = bool(backing or (terminal and path and len(events[-1].notes)>=3))
        position=round((len(events)-1)*min(1.,cursor/max(.01,stop)))
        model_event=events[-1 if terminal else position]
        if mixed:
            chord=len(model_event.notes)>=3
            if terminal and not any(len(g.notes)>=3 for g in chosen):
                chord=True
            if chord and chosen and len(strokes)==1 and (len(chosen[-1].notes)>=3 or
                    (not terminal and events[-1] is strokes[0])):
                chord=bool(terminal)
        pair=bool(not chord and pairs and (len(model_event.notes)==2 or not singles))
        if chord:
            source,up=_chord(events,path,cursor,max(1.,length-.5),previous,pred,rng,mode,i,terminal)
            if source.quality in ('sus2','sus4') and source.quality!=events[source.source].quality:
                if decorated and mode!='develop':
                    source=events[source.source]
                decorated=True
            if i and not terminal and source.source==previous.source and len(events)>1:
                alt = next((g for g in events if g.source!=previous.source and g.root==source.root and g.quality==source.quality and (source.root>=0 or g.notes==source.notes)),None)
                if alt:
                    source,up=alt,alt.up
        elif pair:
            # Keep the interval, resolve to a playable pair and retain movement
            # on the first appearance of a bend, even within a single-note run.
            on_pair=next((g for g in pairs if g is model_event),pairs[-1])
            repeated=any(g.source==on_pair.source for g in chosen)
            source,up=_melody([on_pair],pitch_options,key,minor,int(repeated),previous,pred,rng,mode,terminal,chosen)
        else:
            source,up=_melody(events,pitch_options,key,minor,i,previous,pred,rng,mode,terminal,chosen)
        if chord and source.articulation=='moving-chord':
            # Play a whole bent triad once. Resolve on its original fingering
            # without retriggering the entire bend on the following strokes.
            up=source.up
            seen=any(g.source==source.source for g in chosen)
            if seen:
                delta=0 if terminal or len(events)>1 else (-2 if mode!='develop' else 2)
                if any(n+delta-TUNING[s] not in range(25) for s,n in source.strings):
                    delta=0
                source=replace(source,strings=tuple((s,n+delta) for s,n in source.strings),
                               root=(source.root+delta)%12 if source.root>=0 else -1,
                               pitch_paths=(),articulation='strum')
        express = source.articulation in ('bend-like','slide-like','moving-pair','moving-chord','vibrato-like')
        if terminal:
            gap = length-cursor
        else:
            gap = _rhythm(pred,beat,cursor,stop,typical,mode,varied,rng)
            if len(events)<=2 and i==0:
                gap = min(gap, 1.25 if mode=='space' else 1. if mode=='answer' else .75)
            if not backing and chosen and abs(source.notes[-1]-previous.notes[-1])>=10:
                gap = max(gap,min(.50,stop-cursor))
            if express:
                gap = max(gap,min(stop-cursor,round(min(1.35,source.duration)*2/beat)/2))
                if stop-cursor-gap<.32 and len(chosen)==0:
                    gap = max(.5,stop-cursor-.5)
            rest=0.
            if break_after and cursor+gap>=break_after[0][0]:
                _,pause=break_after.pop(0)
                gap=max(gap,min(stop-cursor,round(2*pause)*.5))
                rest=.29*gap
            if stop-cursor-gap < .205:
                gap = stop-cursor
            varied |= abs(gap-typical)>.13
        gate = float(GATES[_draw(.60*pred[3] - 1.45*abs(GATES-gap),rng,.6)])
        duration = max(.075,min(1.80,beat*(.74*gap+.26*gate)))
        if express:
            duration = min(source.duration, max(duration, beat*gap))
            if source.articulation=='slide-like':
                duration=max(duration,min(.85,beat*gap*.7))
        if not terminal and rest:
            duration=max(.11,min(duration,(gap-rest)*beat))
        muted = chord and not terminal and i>0 and gap>=.48 and (cursor%1>.25 or i%3==2) and rng.random()<.46
        muted = (muted and i>=2 and i-quiet>=3 and source.root==previous.root and gap*beat>.19
                 and source.quality==previous.quality and not express)
        if muted:
            duration *= .69
            quiet=i
        elif not terminal and chord:
            duration=max(duration,beat*gap*.97)
        if terminal:
            duration = max(.71,min(1.72,beat*max(1.24,gap)*1.39, max(.78,source.duration*1.87)))
        accent = float(softmax(pred[4]) @ LEVELS)
        ref = events[round(min(len(events)-1,cursor/length*len(events)))]
        gain = (.45*accent+.30*min(1.7,ref.gain)+.25*min(1.55,source.gain))
        gain *= (1.05 if i==0 else .91 if terminal else (.78 if cursor%1>.21 else 1.02))
        gain *= (.86 if muted else 1.) * rng.uniform(.955,1.045)
        t = cursor*beat
        if i and not terminal:
            t += float(rng.normal(0,min(.009,beat*.013)))
        spread = min(.052, .40*duration, max(0,len(source.strings)-1)*(.0075 if up else .009)*rng.uniform(.86,1.15))
        action = ('damped' if muted else 'strum') if chord and not express else source.articulation
        touch = Touch(t=t,duration=duration,strings=source.strings,gain=float(gain),
                      up=up,spread=spread,root=source.root,quality=source.quality,
                      articulation=action,source=source.source,pitch_paths=source.pitch_paths)
        chosen.append(touch)
        state,pred = musician().step(encode(touch,previous,beat,cursor,backing),state)
        if terminal:
            break
        previous = touch
        cursor += gap
    chosen=connect(events,chosen,beat,mode,rng)
    return Plan(chosen,beat,key,minor,backing,mode,int(seed))
