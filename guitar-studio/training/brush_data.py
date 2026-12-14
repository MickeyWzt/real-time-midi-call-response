"""Grouped brush and harmony training. Keep recorded line/phone pairs on one side of each split."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from studio.features import SR,change_rate
from studio.hand import representation, clips, POINTS
from .corpus import ROOT,RAW,performances,guitarset_split,strum_labels,strum_split
from .hand_data import DST as HAND
from .simulate import mixture

DST=ROOT/'data/brush'


def writer(task):
    split,name,kind,path,labels=task
    target=DST/(split+'_'+kind+'_'+name+'.npz')
    if target.is_file():
        return 0
    if kind=='gs':
        # Reuse aligned features. Ignore any invalid annotation in both tables.
        from studio.strings import TUNING
        with np.load(path,allow_pickle=False) as d:
            x=d['x']
        labels=[g for g in labels if any(0<=n-TUNING[s]<=24 for s,n in zip(g.strings,g.notes))]
        assert len(x)==len(labels)
    else:
        if kind=='sim':
            raw,labels=mixture(path)
        else:
            raw,sr=sf.read(path,dtype='float32')
            raw=change_rate(raw,sr,SR)
        features=clips(representation(raw),[round(g.t*100) for g in labels],POINTS)
        x=np.clip((features+15)*16,0,255).round().astype('uint8')
    y=np.array([[*(float(i in g.pc) for i in range(12)), float(len(g.notes)>=3),g.direction,
                 g.spread if len(g.notes)>=3 and kind=='sim' else -1.] for g in labels],dtype='f')
    np.savez(target,x=x,y=y)
    return len(y)


def main(args):
    DST.mkdir(exist_ok=True,parents=True)
    tasks=[]
    for path in sorted((RAW/'strums').glob('*.strums')):
        split=strum_split(path.stem)
        if split=='test':
            continue
        labels=strum_labels(path)
        for kind in ('line','phone'):
            tasks.append((split,path.stem,kind,path.with_name(path.stem+'_'+kind+'.wav'),labels))
    for n,bpm,seq in performances():
        split=guitarset_split(n)
        if split!='test':
            tasks.append((split,n,'gs',HAND/f'{split}_{n}.npz',seq))
    tasks+=[('dev' if i%11==0 else 'train',str(i),'sim',858200+i,None) for i in range(args.sim)]
    total=0
    with ProcessPoolExecutor(args.jobs) as pool:
        for k,n in enumerate(pool.map(writer,tasks,chunksize=3)):
            total+=n
            if k%100==0: print(k,len(tasks),total,flush=True)
    print('extracted',total,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sim',type=int,default=670)
    p.add_argument('--jobs',type=int,default=4)
    main(p.parse_args())
