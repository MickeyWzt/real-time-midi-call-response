"""Evidence fusion on a completed phrase. No filename, device or test set keys.

Separate touch noise from voiced notes, find repeated soft sweeps, reconcile the
string/fret estimate with a longer harmony context. Never assign a missed
single-string pull-off a chord merely because a previous chord is ringing.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
import functools
import numpy as np
from scipy import fft
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d
from scipy.special import expit
from .events import Touch
from .features import SR,HOP,mono,change_rate,features,spectrum
from .context_ear import context_ear
from .detect import ear
from . import listen
from . import stroke_fusion as fuse
from .pitch import masks,peaks
from .strings import shapes,pick_string,TUNING
from .tonal import chord_for

@dataclass
class Reading:
    notes:list
    noises:list
    contacts:int
    joins:tuple=()
    def describe(self):
        return dict(pitched=len(self.notes),unpitched=self.noises,candidates=self.contacts,connections=self.joins)

@functools.lru_cache(1)
def family():
    lookup={}
    for grip in shapes():
        key=frozenset(n%12 for n in grip.notes)
        lookup.setdefault(key,[]).append(grip)
    return lookup

def fit_grip(pc,old,last,x):
    choices=family().get(pc)
    if not choices:return None
    if old and frozenset(p%12 for p in old.notes)==pc and len(old.notes)>=3:
        found=next((g for g in choices if g.strings==old.strings),None)
        if found:return found
    hz,level=peaks(x[:2020])
    support=np.zeros(95)
    if len(hz):
        pos=69+12*np.log2(hz/440)
        for p,w in zip(pos,level):
            if 38<p<91 and abs(p-round(p))<.4:support[round(p)]=w
    heard=set(old.notes) if old else set()
    def score(g):
        return (.32*len(g.notes)+sum(.85*support[n]+.74*(n in heard) for n in g.notes)
              +.49*support[g.notes[0]]-.125*g.pos-.045*max(g.frets)
              +.78*(last is not None and last==g.strings))
    return max(choices,key=score)

def _detail(x,at,stop):
    seg=x[at:stop]
    if len(seg)<100:return .0,0.,0.
    # Ignore isolated fret scrapes, handling noise and delayed attacks when
    # estimating release. Keep a short but genuinely pitched, choked chord.
    frames=seg[:len(seg)//60*60].reshape(-1,60)
    amp=np.sqrt(np.mean(frames**2,1)+1.e-12)
    peak=float(np.max(amp[:24],initial=0.))
    if peak<.00001:return 0.,0.,peak
    db=uniform_filter1d(amp,4,mode='nearest')
    silent=db<max(.00010,peak*.085)
    count=9
    end=len(amp)
    if len(amp)>count+4:
        ends=np.flatnonzero(np.convolve(silent.astype('i'),np.ones(count,'i'),'valid')==count)
        ends=ends[ends>=6]
        if len(ends):end=int(ends[0])
    useful=db[:end]
    high=np.flatnonzero(useful>peak*.103)
    length=(high[-1]+1)*.005 if len(high) else .005
    return min(len(seg)/SR,float(length)),float(np.percentile(db[:28],64)),peak

def resonance(x,previous,g):
    """A fading chord can temporarily leave one or two prominent strings.
    Confirm a new excitation independently from the detected partials.
    A changed note, a new broadband attack or motion must survive this test.
    """
    if len(previous.strings)<3 or len(g.strings)>2 or g.articulation not in ('pick','double'):
        return False
    if any(p not in previous.notes for p in g.notes):return False
    if previous.t+previous.duration<g.t-.022:return False
    a=round(g.t*SR)
    if a<720 or a+650>len(x) or g.t-previous.t<.098:return False
    window=np.hanning(600).astype('f')
    def energy(t):
        return np.abs(fft.rfft(x[t:t+600]*window,1024))[:510].reshape(-1,5).max(1)
    left=energy(a-710);right=energy(a+48)
    ratio=np.linalg.norm(np.maximum(0.,right-left))/max(1.e-8,np.linalg.norm(right))
    return (ratio<.219 and np.linalg.norm(right[38:])<np.linalg.norm(left[38:])*1.65
            and np.linalg.norm(right)<1.065*np.linalg.norm(left))

def interpret(audio,sr,*,gate_db=-58.,paths=True,prior=None,cache=None,context=None):
    x=change_rate(mono(audio),sr,SR)
    if len(x)<390 or np.max(abs(x))<10.**(gate_db/20):return Reading([],[],0)
    from .rolling import PhraseCache
    if cache is None:cache=PhraseCache()
    feat=None
    if prior is None or context is None:feat=features(cache.raw_grid(x))
    if prior is None:prior=cache.forecast(x,feat,ear(),'fast',ear().back,ear().future)
    z=cache.chord_views(x,feat) if context is None else context
    old=listen.analyze(x,SR,gate_db=gate_db,capture_paths=paths,prior=prior,cache=cache)
    ids=fuse.centers(z,old)
    broad=(z[ids,28]>.50)&(z[ids,1]>.78)
    strumming=bool(len(ids)>=3 and broad.mean()>=.62)
    merged=[];taken=set()
    for j,k in enumerate(ids):
        t=k/100
        window=.096 if strumming and broad[j] else .070
        nearest=min((i for i,g in enumerate(old) if i not in taken and abs(g.t-t)<window),
                    key=lambda i:abs(old[i].t-t),default=None)
        g=old[nearest] if nearest is not None else None
        section=z[k];wide=section[28]
        brush=bool(broad[j] and (section[0]>(.255 if strumming else .43) or g))
        if brush and not strumming and g and len(g.notes)<3 and (wide<.91 or section[1]<.95 or g.pitch_paths):
            brush=False
        single=not brush and g is None and section[0]>.52 and section[1]<.24 and not strumming
        if g is None and not (brush or single):continue
        if nearest is not None:taken.add(nearest)
        if brush and strumming:t=fuse.shared_attack(k,g,z)
        merged.append((t if brush or g is None else g.t,int(k),g,brush))
    for i,g in enumerate(old):
        if i not in taken and all(abs(g.t-r[0])>.072 for r in merged):
            if strumming and not fuse.separate(g,z):continue
            merged.append((g.t,min(len(z)-1,round(g.t*100)),g,False))
    # Deconflict timing before measuring any note lengths.
    keep=[]
    for row in sorted(merged,key=lambda r:r[0]):
        if keep and row[0]-keep[-1][0]<.054:
            if not row[3] and z[row[1],0]<=z[keep[-1][1],0]:continue
            keep.pop()
        keep.append(row)
    notes=[];noises=[];amps=[]
    norm=float(np.percentile(np.abs(x),98.5))+1.e-8
    minimum=10.**(gate_db/20)
    last=None
    for j,(t,k,g,brush) in enumerate(keep):
        center=round(t*SR)
        stop=min(round(keep[j+1][0]*SR) if j+1<len(keep) else len(x),len(x))
        if stop-center<round(.029*SR):continue
        seg=x[center:stop]
        duration,amp,peak=_detail(x,center,stop)
        if amp<minimum*.35 or peak<minimum:continue
        h=z[k]
        # Pre-attack ghost peaks with no persistent energy must not be treated
        # as a pitch decision even if the original detector is overconfident.
        if ((amp<norm*.041 and peak<norm*.15 and h[0]<.57)
                or (duration<.044 and h[0]<.45) or (amp<norm*.012 and h[0]<.81)):
            noises.append(dict(start=round(float(t),4),relative=round(float(amp/norm),4),kind='unpitched'))
            continue
        if brush:
            posterior=.78*h[3:15]+.22*z[k:min(len(z),k+7),16:28].mean(0)
            up_prob=float(h[2])
            if strumming:posterior,up_prob=fuse.consistent(z,k,g,keep,j)
            pc=frozenset(int(v) for v in np.flatnonzero(posterior>.50))
            if len(pc)<3 and strumming and np.partition(posterior,-3)[-3]>.26:
                pc=frozenset(int(v) for v in np.argsort(-posterior)[:3])
            exact=frozenset(n%12 for n in g.notes) if g else None
            if pc not in family() and len(pc)>3 and min(posterior[list(pc)])<.67:
                small=frozenset(int(v) for v in np.argsort(-posterior)[:3])
                if small in family():pc=small
            if g and not strumming and exact!=pc and (g.articulation.startswith('moving') or
                   (len(exact)>3 and h[28]<.97)):
                pc=exact
            grip=fit_grip(pc,g,last,seg)
            if grip is not None and len(pc)>=3:
                move=g and g.articulation=='moving-chord' and grip.strings==g.strings
                if g and g.up is not None:
                    prior_up=(g.direction_confidence if g.up else 1.-g.direction_confidence)
                    up_prob=.84*up_prob+.16*prior_up
                stroke_time=g.spread if g and g.spread>.004 else .008*(len(grip.notes)-1)
                g=Touch(t,max(.036,duration),grip.strings,1.,up_prob>=.5,
                    min(.52*duration,stroke_time),grip.root,grip.quality,
                    'moving-chord' if move else 'strum',g.pitch_paths if move else (),
                    float(h[0]),max(up_prob,1.-up_prob),capture=t)
        if g is None and not brush:
            # Recover a quiet picked note only with periodic corroboration.
            p,w=listen.periodic_note(seg[:975])
            if p is not None and 39.6<=p<=88.3 and w>.70 and h[3+round(p)%12]>.72:
                pitch=int(round(p))
                prev=notes[-1].strings[-1] if notes else None
                string=pick_string(pitch,prev)
                if not notes or (notes[-1].notes!=(pitch,) or h[0]>.62):
                    g=Touch(t,duration,((string,pitch),),confidence=float(h[0]),capture=t)
        if g is None:continue
        if g.root<0 and len(g.strings)>=3:
            r,q=chord_for(g.notes)
            if r>=0:g=replace(g,root=r,quality=q)
        g=replace(g,t=float(t),duration=float(min(len(seg)/SR,max(.032,duration))),
                  source=len(notes))
        if notes and resonance(x,notes[-1],g):
            notes[-1]=replace(notes[-1],duration=g.t+g.duration-notes[-1].t)
            noises.append(dict(start=round(t,4),kind='ringing'))
            continue
        notes.append(g);amps.append(max(amp,1.e-6))
        last=g.strings
    if not notes:return Reading([],noises,len(keep))
    norm=np.median(amps)
    notes=[replace(g,gain=float(np.clip((amp/norm)**.70,.24,1.92))) for amp,g in zip(amps,notes)]
    joins=[]
    if paths:
        from .continuity import refine
        notes,joins=refine(x,notes)
    return Reading(notes,noises,len(keep),tuple(joins))
