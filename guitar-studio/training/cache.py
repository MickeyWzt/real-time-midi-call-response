"""Generate log-frequency training examples. Never read the reserved test audio."""
import argparse
import concurrent.futures
import io
import json
import os
import zipfile

import numpy as np
import soundfile as sf
from studio.features import spectrum, FPS
from .corpus import (CACHE, RAW, TECH, EGFX, gather, guitarset_split, performances,
                     strum_labels, strum_split)
from .simulate import mixture


def write(name, split, audio, rate, labels):
    path = CACHE / (split + '_' + name + '.npz')
    if path.is_file() or split == 'test':
        return
    spec = spectrum(audio, rate)
    data = np.array([[g.t, g.multi, g.direction, *(int(i in g.pc) for i in range(12))] for g in labels], 'f')
    np.savez(path, x=np.log(spec + 1.e-8).astype('float16'), y=data)


def worker(task):
    kind, *params = task
    if kind == 'strum':
        f, source = params
        x, sr = sf.read(f.with_name(f.stem+'_'+source+'.wav'), dtype='float32')
        write(f.stem+"_"+source, strum_split(f.stem), x, sr, strum_labels(f))
    elif kind == 'gset':
        name, labels = params
        with zipfile.ZipFile(RAW / "audio_mono-mic.zip") as z:
            x, sr = sf.read(io.BytesIO(z.read(name+"_mic.wav")), dtype='float32')
        write('gs_'+name, guitarset_split(name), x, sr, labels)
    elif kind == 'electric':
        f, spec = params
        x, sr = sf.read(f.with_suffix('.wav'), dtype='float32')
        labels = gather(json.loads(f.read_bytes()), spec)
        write('electric_'+f.stem, 'train', x, sr, labels)
    elif kind == 'mix':
        idx, = params
        x, labels = mixture(718000+idx)
        write(f'sim_{idx:04d}', 'train' if idx%11 else 'dev', x, 12000, labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--sim', type=int, default=630)
    args = p.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    tasks = []
    for f in sorted((RAW/'strums').glob('*.strums')):
        if strum_split(f.stem) != 'test':
            tasks.extend(('strum',f,source) for source in ('line','phone'))
    for name, bpm, labels in performances():
        if guitarset_split(name) != 'test':
            tasks.append(('gset', name, labels))
    for f in sorted((EGFX/'guitar-techs').glob('P1_*.jams')):
        tasks.append(('electric', f, 'scale'))
    for f in sorted(TECH.glob('P1_chords_*.jams')):
        tasks.append(('electric', f, 'triad'))
    tasks += [('mix',i) for i in range(args.sim)]
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        for i, _ in enumerate(pool.map(worker,tasks,chunksize=4), 1):
            if i%80==0:
                print(i, '/', len(tasks), flush=True)
    print('done',len(tasks))


if __name__ == '__main__':
    main()
