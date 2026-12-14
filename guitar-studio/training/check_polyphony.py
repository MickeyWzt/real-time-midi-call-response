"""Known trajectories in overlapping three-string chords.

The sources are real individual plucks. Changes in pitch and the mixes are
constructed numerically and must not be described as live polyphonic playing.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json

import numpy as np
from studio.strings import shapes
from studio.listen import analyze
from studio.pitch import contours
from .simulate import pick,TRAIN_PICKUPS,TEST_PICKUPS
from .corpus import REPORTS
from .check_notes import doubles

POS=[g for g in shapes() if len(g.notes)==3 and min(f for f in g.frets if f>=0)>=2 and
     max(g.frets)<=17 and len(set(n%12 for n in g.notes))==3]


def trio(seed,held=False):
    rng=np.random.default_rng(seed)
    pickup=rng.choice(TEST_PICKUPS if held else TRAIN_PICKUPS)
    shape=POS[rng.integers(len(POS))]
    x=np.zeros(16200,'f')
    times=.105+np.arange(3)*rng.uniform(.003,.015)
    if rng.random()<.5:
        times=times[::-1]
    bends=[0,0,0]
    for s in rng.choice(3,size=1+seed%2,replace=False):
        bends[s]=int(rng.choice([1,2]))
    for (string,n),d,at in zip(shape.strings,bends,times):
        pick(x,at,1.01,string,n,pickup,rng.uniform(.032,.065),12000,modulation=d)
    return x,shape,bends,times


def errors(paths,t0,times,bends):
    result=[]
    for (_,path),t,d in zip(paths,times,bends):
        stamp,delta=np.asarray(path).T
        q=np.linspace(.038,.94,50)
        expected=np.interp(q,[0,.10,.34,.55,.82,1.],[0,0,d,d,0,0])
        actual=np.interp(q+t-t0,stamp,delta)
        result.append(round(float(np.mean(abs(expected-actual))),5))
    return result


def trials(start,count,held=False,oracle=False):
    groups={'one_moving':Counter(),'two_moving':Counter()}
    rows=[]
    for seed in range(start,start+count):
        x,shape,bends,times=trio(seed,held)
        section='two_moving' if seed%2 else 'one_moving'
        r=groups[section]
        r['count']+=1
        y=analyze(x,12000)
        item=dict(seed=seed,desired=shape.notes,bends=bends,detected=[g.notes for g in y])
        if len(y)==1 and y[0].notes==shape.notes:
            r['start_notes']+=1
            g=y[0]
            curves=g.pitch_paths
            if oracle:
                curves=contours(x[round(g.capture*12000):],g.strings)
            if len(curves)==3:
                item['mae']=errors(curves,g.capture,times,bends)
                r['all_trajectories']+=int(max(item['mae'])<=.35)
                r['identified_motion']+=int(g.articulation=='moving-chord')
        rows.append(item)
    print('triple',groups,flush=True)
    return dict(total=groups,cases=rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--held',action='store_true')
    p.add_argument('--oracle',action='store_true',help='examine direct pitch tracks for correctly guessed initial notes')
    args=p.parse_args()
    if args.held and args.oracle:
        raise ValueError('The held-out run must use the actual public gesture output')
    results=trials(815270 if args.held else 618572,240 if args.held else 120,args.held,args.oracle)
    if not args.oracle:
        label='test' if args.held else 'dev'
        both=doubles(base=958230 if args.held else 789512,n=240 if args.held else 120)
        (REPORTS/('polyphony_'+label+'.json')).write_text(json.dumps(dict(double=both,triple=results),indent=1))


if __name__=='__main__':
    main()
