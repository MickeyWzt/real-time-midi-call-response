"""Condition a harmonic destination on several changes and a sounding tonic.

A rare colour can develop on top of a likely root motion. The proposed
voice-leading is subsequently checked on actual frets, not just symbols.
"""
from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
import math
import numpy as np
from scipy.special import log_softmax,softmax
from . import changes,tonal
from .strings import INTERVALS,TUNING
from .harmony import chord
from .events import Touch

def sounded(events,evidence,intent):
    if not evidence or not intent.strummed:return intent
    atoms=[]
    for n in evidence:
        t,d=n['start'],n['end']-n['start']
        q=n['quality'];root=n['root']
        if q not in changes.QUAL:continue
        sounded={int((root+k)%12) for k in INTERVALS[q]}
        rows=[g for g in events if t-.07<=g.t<n['end']+.15 and g.multi]
        partial=sum({p%12 for p in g.notes}<=sounded for g in rows)
        direct=sum(g.root==root and g.quality==q for g in rows)
        agreement=(intent.cycle and direct>=1 and partial>=3 and partial>=.42*len(rows))
        if n['root_conf']<(.32 if agreement else .43) or d<min(.35,intent.pulse*.49):continue
        if n['confidence']<(.134 if agreement else .21) and q not in ('','m'):continue
        if t>events[-1].t+.125:continue
        # Keep actual hand shapes in events. These heard changes are
        # harmonic evidence only, never converted directly into a fingering.
        notes=tuple((i,48+root+v) for i,v in enumerate(INTERVALS[q]))
        audible=[g for g in events if t-.09<=g.t<n['end']-.02]
        strength=max([g.gain for g in audible]+[.75])
        if atoms and atoms[-1].root==root and atoms[-1].quality==q:
            atoms[-1]=replace(atoms[-1],duration=n['end']-atoms[-1].t)
            continue
        atoms.append(Touch(float(t),float(d),notes,min(1.3,strength),root=root,quality=q,confidence=n['confidence']))
    if not atoms:return intent
    dominant=[g for g in atoms if g.confidence>.4 or g.duration>1.37*intent.pulse]
    if not dominant:return intent
    old=intent.harmonic_run
    if old and len(old)==len(atoms) and all(a.root==b.root and a.quality==b.quality for a,b in zip(old,atoms)):
        return intent
    if len(events)<6 and len(old)==1 and old[0].confidence>.78 and len(atoms)==1 and atoms[0].root!=old[0].root:
        return intent
    support=sum(g.duration for g in atoms)
    if support<.52*min(12.,events[-1].t+events[-1].duration-events[0].t):return intent
    k=tonal.infer([g.notes for g in atoms],
              [max(.18,g.duration)**.64*(.49+.51*g.confidence) for g in atoms],[g.root for g in atoms])
    if len(atoms)==1 and atoms[0].quality=='7':
        r=atoms[0].root
        base=np.array(k.weights);base[(10+r)%12]=1.
        k=replace(k,tonic=r,mode='mixolydian',weights=tuple(map(float,base)))
    return replace(intent,harmonic_run=tuple(atoms),key=k)

def encode(context,intent):
    hear=[]
    def add(roots,beat):
        recent=[g for g in roots if g.root>=0 and g.quality in changes.QUAL]
        for i,g in enumerate(recent):
            step=changes.label(g.root-intent.key.tonic,g.quality)
            width=(recent[i+1].t-g.t if i+1<len(recent) else g.duration)/beat
            if hear and hear[-1][0]==step:hear[-1][1]+=width
            else:hear.append([step,width,0.])
    if not intent.changed:
        for t in context.turns[-2:]:
            add(t.user,t.feel.local)
            add(t.response,t.feel.local)
    add(intent.harmonic_run,intent.pulse)
    if not hear:
        start=changes.label(0,'m' if intent.key.minor else '')
        hear=[[start,1.,0.]]
    seq=np.zeros((changes.N,3),'f')
    seq[:,0]=-1
    a=np.array(hear[-changes.N:],'f')
    a[:,1]=np.log(np.clip(a[:,1]/max(.12,np.median(a[:,1])),.22,5.))
    seq[-len(a):]=a
    return seq

@lru_cache(24)
def material(k):
    return tuple(chord((k+i)%12,q) for i in range(12) for q in changes.QUAL)

def options(intent,context,steps,rng,count=9):
    """Beam with both free and explicitly directed continuation hypotheses."""
    key=intent.key
    heard=intent.harmonic_run
    tonic=key.tonic
    heads=material(tonic)
    m=int(key.minor)
    history=encode(context,intent)
    last=int(history[-1,0])
    if intent.support:
        return [(0.,(heads[last],)*steps)]
    t=changes.label(0,'m' if m else '')
    n=len(heads)
    tags=[q for r,q in map(changes.parse,range(n))]
    popular={g.quality for g in heard}
    repeated={changes.label(g.root-tonic,g.quality) for g in heard if g.quality in changes.QUAL}
    # A repeated suspended or seventh grip is stronger evidence than the
    # major/minor mode posterior of a three-note input by itself.
    extended=bool({'7','m7','maj7','6'}&popular)
    natural=np.asarray(key.weights)
    color=np.zeros(n)
    closeness=np.zeros(n)
    liken=np.zeros((n,n))
    tones=np.zeros((n,12))
    for i,h in enumerate(heads):
        notes=np.asarray(h.notes);q=h.quality
        scale_loss=np.maximum(0.,.72-natural[notes]).sum()
        quality=.43*(q in popular)+.26*(i in repeated)
        if q=='5' and q not in popular:quality-=.55
        if extended:quality+=.74*(q in ('m7','7','maj7','6'))
        if q in ('add9','sus4','sus2'):quality+=.25*intent.ringing
        if not m and q=='m' and h.root==tonic and q not in popular:quality-=2.15
        if m and q=='' and h.root==tonic and q not in popular:quality-=1.75
        if not m and q=='7' and h.root==tonic and q in popular:quality+=1.11
        color[i]=quality-1.73*scale_loss
        closeness[i]=float(h.root==tonic)+.34*(i==t or i in repeated and h.root==tonic)
        tones[i,notes]=1.
    liken=tones@tones.T
    # Smooth the chord probabilities at root and quality levels so a
    # progression learnt from pop songs can speak in jazz or open fifths.
    common=np.array([i//len(changes.QUAL) for i in range(n)])
    roots=[g.root for g in heard if g.root>=0]
    wandering=len(set(roots))>=3 and steps>=3 and not intent.cycle.thumb if intent.cycle else False
    # A short refrain can be intentional. If the player *left* three
    # different grips, however, immediately bouncing between the last two
    # defeats the trajectory, especially when the first is still ringing.
    displaced=tuple((v-tonic)%12 for v in roots[-2:])
    headroom=float(np.clip((1.-key.confidence)*1.3,.22,.97))
    base=[(0.,(),history)]
    for j in range(steps):
        distance=steps-j
        seq=np.stack([a[2] for a in base])
        b=len(seq)
        goal=np.full(b,t if 2<=distance<=changes.MAX_STEP else -1,int)
        dist=np.full(b,distance if goal[0]>=0 else 0,int)
        if dist[0] and intent.role!='develop':
            u=np.concatenate((seq,seq))
            logits,_=changes.predict(u,np.full(b*2,m),np.r_[goal,np.full(b,-1)],np.r_[dist,np.zeros(b,int)])
            z=.61*logits[:b]+.39*logits[b:]
        else:z,_=changes.predict(seq,np.full(b,m),np.full(b,-1),np.zeros(b,int))
        p=softmax(z/1.19,axis=1)
        r=p.reshape(b,12,-1).sum(2)
        r=np.repeat(r,len(changes.QUAL),axis=1)
        step=.39*np.log(.0011+p)+.56*np.log(.006+r)+color
        if distance==1:
            vague=intent.role in ('develop','invite')
            step+=closeness*(.43 if vague else .93+1.11*intent.pressure)
        elif j==0 and heads[last].root==tonic and steps>1:
            step-=.68*closeness
        next=[]
        for i,(score,ids,history) in enumerate(base):
            prev=int(history[-1,0])
            voice=.21*liken[prev]-.89*(common==common[prev])
            ranked=step[i]+voice
            if ids:ranked[list(set(ids))]-=.66
            if wandering:
                seen=displaced+tuple(common[k] for k in ids)
                if len(seen)>=2:
                    ranked-=(.53+.39*headroom)*(common==seen[-2])
                if len(seen)>=3 and seen[-3]==seen[-1]:ranked-=1.32*(common==seen[-2])
                if not j:ranked+=.26*(~np.isin(common,displaced))
                if distance==1:ranked-=headroom*.38*closeness
            ranked[prev]=-1000.
            if not j and context.last:
                start=context.last.response[0]
                if start.root>=0 and start.quality in changes.QUAL:
                    ranked[changes.label(start.root-tonic,start.quality)]-=1.04
            explore=.206+.16*(intent.role=='develop')
            ranked+=explore*rng.gumbel(size=n).clip(-1.9,2.65)
            for k in np.argsort(-ranked)[:9]:
                row=np.roll(history,-1,axis=0)
                row[-1]=[k,0.,float(not j)]
                next.append((float(score+ranked[k]),ids+(int(k),),row))
        next.sort(reverse=True,key=lambda v:v[0])
        base=[];groups={}
        for item in next:
            sig=tuple(int(common[v]) for v in item[1])
            if groups.get(sig,0)>=3:continue
            base.append(item);groups[sig]=groups.get(sig,0)+1
            if len(base)>=max(count,11):break
    return [(score,tuple(heads[int(i)] for i in row)) for score,row,h in base[:count]]
