"""Independent pickups and physical notes for the string count and pitch auxiliary net."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import io
import json
import zipfile

import numpy as np
import soundfile as sf
from scipy import signal

from studio.features import SR, change_rate
from studio.strings import TUNING, shapes
from studio.texture import inputs
from .corpus import RAW, TECH, ROOT, EGFX, gather, performances, guitarset_split
from .simulate import TRAIN_PICKUPS, pick

DEST = ROOT/'data/texture.npz'


def row(x, notes, weight):
    y = np.zeros(50,'f')
    y[0] = min(4,len(notes))-1
    for n in notes:
        if 40 <= n <= 88:
            y[n-39] = 1.
    return np.r_[inputs(x),y,np.float32(weight)]


@lru_cache(1)
def library():
    triads = [g for g in shapes() if len(g.strings)==3]
    wide = [g for g in shapes() if len(g.strings)>3]
    return triads,wide


def simulated(seed):
    rng = np.random.default_rng(seed)
    rows=[]
    triads,wide = library()
    for i in range(350):
        category = int(rng.integers(4))
        if category==0:
            s = int(rng.integers(6))
            strings = [(s,TUNING[s]+int(rng.integers(17)))]
        elif category==1:
            s = int(rng.integers(5))
            t = int(rng.integers(s+1,min(6,s+4)))
            f = int(rng.integers(14))
            strings = [(s,TUNING[s]+f), (t,TUNING[t]+int(np.clip(f+rng.integers(-3,5),0,17)))]
        else:
            choices = triads if category==2 else wide
            strings = choices[int(rng.integers(len(choices)))].strings
        pk = TRAIN_PICKUPS[int(rng.integers(3))]
        y = np.zeros(3450,'f')
        tuning = rng.uniform(-.26,.26)
        delay = rng.uniform(.001,.017)
        for j,(s,n) in enumerate(strings[::int(rng.choice([-1,1]))]):
            bend = float(rng.choice([-1,0,0,0,0,1,2])) if category<=1 else 0.
            pick(y,.008+delay*j,.258,s,n,pk,rng.uniform(.025,.086),SR,bend,tuning)
        if rng.random()<.4:
            y = np.tanh(y * rng.uniform(1.,7.))
        if rng.random()<.37:
            for _ in range(2):
                k = int(rng.integers(75,460))
                y[k:]+=y[:-k]*rng.uniform(-.28,.28)
        if rng.random()<.80:
            a = rng.uniform(-.82,.82)
            y = signal.lfilter([1.,a],[1.,0.],y)
        y = y + rng.normal(0.,rng.uniform(0,.0025),len(y))
        start = int(rng.integers(40,640))
        length = int(rng.integers(780,2400))
        rows.append(row(y[start:start+length],[n for s,n in strings],1.))
    return 'sim',np.stack(rows)


def extract(task):
    source,name,labels = task
    if source=='sim':
        return simulated(name)
    if source.startswith('gs'):
        with zipfile.ZipFile(RAW/'audio_mono-mic.zip') as z:
            x,sr = sf.read(io.BytesIO(z.read(name+'_mic.wav')),dtype='float32')
        weight=.42
    else:
        x,sr = sf.read(name.with_suffix('.wav'),dtype='float32')
        weight = 6. if source=='triad' else 1.45
    y = change_rate(x,sr,SR)
    results=[]
    for i,g in enumerate(labels):
        if not g.notes or min(g.notes)<40 or max(g.notes)>88:
            continue
        stop = labels[i+1].t if i+1<len(labels) else len(y)/SR
        gap = min(g.length+.025,stop-g.t)
        for start,end in (((.01,.1),(.04,.225),(.092,.26),(.04,.14)) if source=='triad' else
                          ((.013,.107),(.031,.19)) if source=='scale' else ((.027,.183),)):
            a,b = round((g.t+start)*SR),round((g.t+min(gap,end))*SR)
            if b-a<725 or b>len(y):
                continue
            results.append(row(y[a:b],g.notes,weight))
    return source,np.asarray(results,dtype='f')


def main(args):
    tasks = []
    for f in sorted((EGFX/'guitar-techs').glob('P1_*.jams')):
        tasks.append(('scale',f,gather(json.loads(f.read_bytes()),'scale')))
    for f in sorted(TECH.glob('P1_chords_*.jams')):
        tasks.append(('triad',f,gather(json.loads(f.read_bytes()),'triad')))
    for n,b,seq in performances():
        if guitarset_split(n)=='test':
            continue
        tasks.append(('gs_'+guitarset_split(n),n,seq))
    tasks.extend(('sim',9000+k,None) for k in range(args.tasks))
    by_type={}
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,(key,result) in enumerate(pool.map(extract,tasks)):
            if len(result):
                by_type.setdefault(key,[]).append(result)
            if i%40==0:
                print(i,'/',len(tasks),flush=True)
    data = {k:np.vstack(v) for k,v in by_type.items()}
    for k,x in data.items():
        print(k,x.shape, np.bincount(x[:,-51].astype(int)))
    np.savez(DEST,**data)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--tasks',type=int,default=128)
    main(p.parse_args())
