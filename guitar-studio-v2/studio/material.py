"""Respect audited durations without editing upstream instrument recordings."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import json
from .instrument import bank,SR
from . import repair

@lru_cache(1)
def limits():
    data=json.loads((Path(__file__).resolve().parents[1]/'models/limits.json').read_bytes())
    return {n:{tuple(map(int,k.split('-'))):i for k,i in rows.items()} for n,rows in data.items()}

def boundary(lib,key):
    return limits().get(lib.name,{}).get(key)

def alternatives(lib,key,family,layer,technique):
    name=lib.name;s,p,v=key
    if name in ('steel','nylon','electric'):
        for k in range(5 if name=='electric' else 3):yield lib,(s,p,k)
        if name=='electric':
            for b in ('touch','touch_bridge'):yield bank(b),(s,p,0)
    elif name=='soundboard' and v<9:
        for k in range(3*(v//3),3*(v//3)+3):yield lib,(s,p,k)
        if v<6:yield bank('steel'),(s,p,layer)
    elif name=='articulations' and v==0:
        for b in ('touch','touch_bridge'):yield bank(b),(s,p,2)
    elif name.startswith('touch') and v<10:
        for b in ('touch','touch_bridge'):yield bank(b),(s,p,v)
        if v!=2:
            yield bank('electric'),(s,p,layer)
            yield bank('touch'),(s,p,0)

def safe(shot,lib,key,profile):
    end=boundary(lib,key)
    if end is None:return lib,key
    want=min(shot.hold+round(.15*SR),shot.next_contact+round(.02*SR) if shot.next_contact else 15*SR)
    if end>want+round(.033*SR):return lib,key
    # Keep the same string and fret; prefer adjacent velocities to a
    # damaged long note. The performance event itself must not be shortened.
    choices=[]
    for other,k in alternatives(lib,key,profile.family,shot.layer,shot.technique):
        if k not in other.info:continue
        safe=min(other.info[k]['samples'],boundary(other,k) if boundary(other,k) is not None else 40*SR)
        if safe<min(want,.135*SR):continue
        score=abs(k[2]-key[2])*.06+float(other.name!=lib.name)*.88
        score+=max(.0,(want+.029*SR-safe)/SR)*8.
        choices.append((score,other,k))
    if not choices:return lib,key
    return min(choices,key=lambda x:x[0])[1:]

def excitation(lib,key):
    y=repair.read(lib,key)
    end=boundary(lib,key)
    if end is None or end>=len(y):return y
    # Never allow a weaker layer to vanish solely on a pitch-tracker
    # ambiguity if no alternative exists. Flagged digital edges are strict.
    if not end:return y
    return y[:max(1,end-224)]
