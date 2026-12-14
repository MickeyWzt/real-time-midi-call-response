"""Frame-aligned training examples for six string, pitch and count prediction."""
from concurrent.futures import ProcessPoolExecutor
import io
import zipfile
import argparse
import numpy as np
import soundfile as sf

from studio.features import SR,change_rate
from studio.hand import representation,clips,POINTS
from studio.strings import TUNING
from .corpus import ROOT,RAW,performances,guitarset_split
from .simulate import mixture

DST=ROOT/'data'/ 'hand'


def example(task):
    split,name,labels=task
    dest=DST/f'{split}_{name}.npz'
    if dest.exists():
        return 0
    if isinstance(labels,int):
        x,labels=mixture(labels)
    else:
        with zipfile.ZipFile(RAW/'audio_mono-mic.zip') as z:
            x,s=sf.read(io.BytesIO(z.read(name+'_mic.wav')),dtype='float32')
        x=change_rate(x,s,SR)
    frets=np.zeros((len(labels),6),'int16')
    for i,g in enumerate(labels):
        for string,n in zip(g.strings,g.notes):
            fret=n-TUNING[string]
            if 0<=fret<=24:
                frets[i,string]=fret+1
    valid=np.flatnonzero(frets.any(1))
    at=np.array([round(labels[i].t*100) for i in valid])
    seq=clips(representation(x),at,POINTS)
    quantized=np.clip(np.rint((seq+15)*16),0,255).astype('uint8')
    np.savez(dest,x=quantized,y=frets[valid])
    return len(at)


def main(args):
    DST.mkdir(parents=True,exist_ok=True)
    tasks=[(guitarset_split(name),name,labels) for name,bpm,labels in performances()
           if guitarset_split(name)!='test']
    tasks+= [('dev' if n%11==0 else 'train',f'sim{n:04d}',718000+n) for n in range(args.sim)]
    total=0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i,n in enumerate(pool.map(example,tasks,chunksize=3)):
            total+=n
            if i%75==0:
                print(i,len(tasks),total,flush=True)
    print('prepared',total,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--sim',type=int,default=465)
    p.add_argument('--jobs',type=int,default=4)
    main(p.parse_args())
