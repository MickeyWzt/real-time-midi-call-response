"""Search the fretboard for feasible chord voicings and partial grips.

Generation has its own voicing space. The transcription vocabulary remains
stable; expanding performance choices must not change detector class indices.
"""
from __future__ import annotations
from functools import lru_cache
from itertools import product
from .strings import Shape,TUNING,INTERVALS,shapes

def possible(strings):
    """A barre can hold strings above its fret, never a lower or open one."""
    if not strings:return False
    s=[i for i,p in strings]
    if len(set(s))!=len(s) or min(s)<0 or max(s)>5:return False
    frets=[p-TUNING[i] for i,p in sorted(strings)]
    if min(frets)<0 or max(frets)>22:return False
    positives=[f for f in frets if f]
    if not positives:return True
    low=min(positives)
    if max(positives)-low>(4 if low<8 else 5):return False
    if len(positives)<=4:return True
    left=frets.index(low);right=len(frets)-1-frets[::-1].index(low)
    if min(frets[left:right+1])<low:return False
    return 1+sum(f>low for f in positives)<=4

def effort(shape):
    u=[v for v in shape.frets if v>0]
    return (max(u,default=0)-min(u,default=0)+shape.pos*.218+.53*len(set(u))+
             .12*sum(t>0 for t in shape.frets)+.92*(shape.notes[0]%12!=shape.root))

def enumerate_grips(root,q):
    notes=set((root+p)%12 for p in INTERVALS[q])
    limits=[tuple(k for k in range(16) if (t+k)%12 in notes) for t in TUNING]
    # Restrict to adjacent strings for continuous pick sweeps. A subset
    # may be pinched by the fingers, including non-adjacent bass notes.
    for start in range(4):
        for stop in range(start+max(len(notes),3),7):
            for frets in product(*limits[start:stop]):
                if max(frets)-min(frets)>5:continue
                if max(frets)>12 and min(frets)>11:continue
                p=[TUNING[i]+f for i,f in enumerate(frets,start)]
                if {n%12 for n in p}!=notes or len(set(p))!=len(p):continue
                if any(a>=b for a,b in zip(p,p[1:])):continue
                if p[0]<48 and p[1]-p[0]<4:continue
                g=Shape(root,q,(-1,)*start+frets+(-1,)*(6-stop))
                if possible(g.strings):yield g

def compile_grips(root,q):
    known={v.frets:v for v in shapes() if (v.root,v.quality)==(root,q) and v.pos<=11 and possible(v.strings)}
    variants={g.frets:g for g in enumerate_grips(root,q)}
    variants.update(known)
    priorities=sorted(variants.values(),key=effort)
    # Keep distinct treble, bass and neck positions, not just low frets.
    groups={}
    for v in priorities:
        sig=(v.notes[-1],v.notes[0]%12,min(5,len(v.notes)))
        groups.setdefault(sig,v)
    extra=list(groups.values())[:32]
    return tuple({**known,**{v.frets:v for v in extra}}.values())

@lru_cache(1)
def library():
    import numpy as np
    from pathlib import Path
    table={}
    with np.load(Path(__file__).resolve().parents[1]/'models/grips.npz',allow_pickle=False) as z:
        for tag in z.files:
            k,q=tag.split(':');root=int(k)
            table[root,q]=tuple(Shape(root,q,tuple(v)) for v in z[tag].tolist())
    return table

def palette(root,q):return library()[root,q]

@lru_cache(1)
def standard():
    d={}
    for g in shapes():
        if g.pos<=11 and possible(g.strings):d.setdefault((g.root,g.quality),[]).append(g)
    # These missing colours are needed across all twelve transpositions.
    for q in INTERVALS:
        for r in range(12):
            if (r,q) not in d:d[r,q]=list(palette(r,q))
    return {k:v for k,v in d.items() if v}

if __name__=='__main__':
    import numpy as np
    from research.run import MODELS,arrays
    arrays(MODELS/'grips.npz',**{f'{r}:{q}':np.array([g.frets for g in compile_grips(r,q)],'i1')
            for q in INTERVALS for r in range(12)})
