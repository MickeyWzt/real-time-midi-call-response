"""Fit a local playing profile from a set of full performances. No audio export."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import soundfile as sf
from fy.ear import at48,SR
from .features import extract,region
from .reference_fit import fit,report

def read(files):
    rows=[]
    for path in files:
        x,rate=sf.read(path,dtype='float32')
        x=at48(x,rate)
        if len(x)<SR*3 or not np.isfinite(x).all() or abs(x).max()<1.e-5:
            raise ValueError('Use finite, audible performances at least three seconds long.')
        start,stop=region(x)
        events=extract(x,start,stop)
        if events[-1]['t']-events[0]['t']<2.25 or not any(
                e['drop'] is not None for e in events[1:-1]):
            raise ValueError('Select longer examples with some distinct, spaced attacks.')
        rows.append(dict(key=str(len(rows)),sha256=hashlib.sha256(x.tobytes()).hexdigest(),events=events))
    if len({r['sha256'] for r in rows})!=len(rows) or len(rows)<2:
        raise ValueError('Supply at least two distinct recordings.')
    return rows

def main():
    args=argparse.ArgumentParser()
    args.add_argument('recordings',type=Path,nargs='+')
    args.add_argument('--out',type=Path,required=True)
    opt=args.parse_args()
    rows=read(opt.recordings)
    print('Leave-one-recording-out prediction:',report(rows)['overall'])
    params=fit(rows).p
    export={key:params[key] for key in ('timing','accent','fade','spread','intervals','counts')}
    if not all(np.isfinite(a).all() for a in export.values()):raise ValueError('Non-finite parameters')
    with opt.out.open('xb') as f:np.savez_compressed(f,**export)

if __name__=='__main__':main()
