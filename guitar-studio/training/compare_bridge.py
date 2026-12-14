"""Read-only legacy recognizer comparison on the identical mono samples and labels.

Only this optional benchmark loads the previous bridge. It must not be imported by
the application. It does not start the earlier AI, access MIDI, or open a device.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from .corpus import ROOT, RAW, REPORTS, strum_labels, strum_split
from .score import old_benchmark, score, rates
from .simulate import TRAIN_PICKUPS
from studio.listen import analyze
from studio.features import mono

BRIDGE=ROOT/'training/reference'


def old(x,sr):
    if str(BRIDGE) not in sys.path:
        sys.path.insert(0,str(BRIDGE))
    sys.dont_write_bytecode=True
    from guitar_chords import PerformanceTracker
    model=PerformanceTracker(sr)
    groups={}
    for e in model.feed(x)+model.finish():
        if e.kind=='note_on':
            t=(e.attack if e.attack is not None else e.sample)/sr
            groups.setdefault(t,[]).append(e)
    result=[]
    for t,group in sorted(groups.items()):
        pitches=tuple(e.note for e in group)
        result.append(SimpleNamespace(t=t,notes=pitches,multi=len(pitches)>1,
                      up=pitches[0]>pitches[-1] if len(pitches)>1 else None,
                      strings=tuple(sorted((e.channel-1,e.note) for e in group))))
    return result


def fast():
    results={}
    for dt in (.42,.25,.18,.15,.125,.1):
        totals={'bridge':Counter(),'studio':Counter()}
        for pickup in TRAIN_PICKUPS:
            for ring in (True,False):
                x,s,ref=old_benchmark(dt,pickup,ring)
                for label,listener in [('bridge',old),('studio',analyze)]:
                    totals[label].update(score(ref,listener(x,s),min(dt*.49,.06))[0])
        pair={key:rates(count) for key,count in totals.items()}
        for stats in pair.values():
            stats.pop('fingering',None)
            stats.pop('fingering_recall',None)
        results[str(dt)]=pair
        print(dt,{k:(v['both'],v['refs'],v['detected']) for k,v in pair.items()},flush=True)
    return results


def compare(task):
    f,src=task
    refs=strum_labels(f)
    file=f.with_name(f.stem+'_'+src+'.wav')
    raw,sr=sf.read(file,dtype='float32')
    x=mono(raw)
    rows={'recording':f.stem,'source':src,'samples':len(x),'rate':sr,
          'sha256_mono':hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()}
    for name,listener in [('bridge',old),('studio',analyze)]:
        prediction=listener(x,sr)
        rows[name]=dict(score(refs,prediction,.06)[0])
    return rows


def run(split,jobs):
    tasks=[(path,src) for path in sorted((RAW/'strums').glob('*.strums'))
           if strum_split(path.stem)==split for src in ('line','phone')]
    assert len(tasks)==(54 if split=='test' else 24)
    records=[]
    with ProcessPoolExecutor(jobs) as pool:
        for row in pool.map(compare,tasks):
            records.append(row)
            print(len(records),len(tasks),row['recording'],row['source'],
                  row['bridge'].get('both',0),row['studio'].get('both',0),row['studio']['refs'],flush=True)
    totals={}
    for src in ('line','phone'):
        rows=[r for r in records if r['source']==src]
        totals[src]={}
        for name in ('bridge','studio'):
            stats=Counter()
            for r in rows:
                stats.update(r[name])
            totals[src][name]=rates(stats)
        totals[src]['recordings']=len(rows)
        totals[src]['studio_higher_joint']=sum(r['studio'].get('both',0)>r['bridge'].get('both',0) for r in rows)
    return dict(summary=totals,records=records)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['dev','test','fast'],default='fast')
    p.add_argument('--jobs',type=int,default=3)
    args=p.parse_args()
    result=fast() if args.split=='fast' else run(args.split,args.jobs)
    result['bridge_sha256']={n:hashlib.sha256((BRIDGE/n).read_bytes()).hexdigest() for n in
                            ('guitar_chords.py','guitar_shapes.py','guitar_tracker.py')}
    (REPORTS/f'comparison_{args.split}.json').write_text(json.dumps(result,indent=1))


if __name__=='__main__':
    main()
