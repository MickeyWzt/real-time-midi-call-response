"""Bind the timbre renderer to an actual performed steel string part."""
from __future__ import annotations
import numpy as np
from .instrument import SR
from . import winding,resonator

NAME='body_2'
DEPTH=.77
NOISE=1.

def contact_matrix(notes,log):
    rows=[]
    for i,(g,record) in enumerate(zip(notes,log)):
        direction=-.5 if g.up is None else float(g.up)
        for c in record['strings']:
            onset=c['contact_sample']/SR
            velocity=c['key'][-1]%3
            rows.append((onset,onset+c['hold'],6-c['string'],c['pitch'],
                         c['relative_gain'],velocity,i,direction))
    return np.array(sorted(rows),'f')

def apply(tracks,score,profile,log):
    if profile.family!='steel' or profile.selection not in ('auto','locked','steel'):return tracks
    if not score.search.get('left_hand'):return tracks
    if len(score.gestures)<2:return tracks
    if profile.wood and DEPTH:
        moves=contact_matrix(score.gestures,log)
        if len(moves):
            stats={}
            improved=resonator.process(tracks.T,SR,moves,profile.wood,amount=DEPTH,
                  w=resonator.load(NAME),stats=stats)
            stats.update(model=NAME,amount=DEPTH)
            energy=np.std(tracks.sum(0))
            ref=np.std(improved.sum(1))
            if ref>1.e-6 and np.isfinite(ref):
                improved*=float(np.clip(energy/ref,.36,3.84))
                tracks=improved.T.copy()
                log[0]['body_transfer']=stats
    if NOISE:
        weight=.45 if score.search.get('style')=='fingerstyle' else .86
        log[0]['handling']=winding.perform(tracks,score,NOISE*weight)
    return tracks
