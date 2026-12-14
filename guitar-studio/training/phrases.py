"""Build the gesture corpus from GuitarSet and direction-labelled acoustic performances."""
from __future__ import annotations

import io
import zipfile
import numpy as np
import soundfile as sf
from .corpus import ROOT, RAW, guitarset_split, strum_split, strum_labels, performances
from studio.strings import shapes
from studio.events import Touch
from studio.phrase_net import encode, buckets

DATA = ROOT / 'data/phrases.npz'


def prepare(seq, beat, backing, audio, sr):
    if len(seq) < 5:
        return None
    amps = np.array([np.sqrt(np.mean(audio[max(0,int(g.t*sr)):int((g.t+.095)*sr)]**2)+1.e-9)
                     if g.t < len(audio)/sr-.01 else 0 for g in seq])
    db = np.clip(amps / max(.0001,np.median(amps)), .23, 2.9)**.72
    events = []
    for i,g in enumerate(seq):
        if not g.strings:
            grip = min((sh for sh in shapes() if sh.root==g.root and sh.quality==g.quality),
                       key=lambda sh: sh.pos+max(sh.frets)*.4-.9*len(sh.strings))
            strings = grip.strings
            duration = min(2*beat,(seq[i+1].t-g.t)*.92 if i+1<len(seq) else beat)
        else:
            strings = tuple(zip(g.strings,g.notes))
            duration = g.length
        events.append(Touch(g.t, duration, strings, float(db[i]), None if g.direction<0 else bool(g.direction)))
    x = [encode(g,events[i-1] if i else None,beat,(g.t-events[0].t)/beat,backing)
         for i,g in enumerate(events)]
    y = [buckets(g,events[i-1] if i else None,beat) for i,g in enumerate(events)]
    if not seq[0].strings:
        # Recorded strum files label chord roots and direction, but no string
        # count, gate or upper-voice motion. Do not supervise those heads.
        y = [(row[0],-1,-1,-1,row[4],row[5]) for row in y]
    return np.array(x[:-1],dtype='f'), np.array(y[1:],dtype='int64')


def estimate(times):
    delta = np.diff(times)
    candidates = np.arange(.33,.91,.002)
    units = np.array([.25,.333,.5,.667,.75,1.,1.5,2.,3.])
    overlap = np.abs(delta[None,:,None]/candidates[:,None,None]-units)
    cost = np.minimum(.32, (overlap + np.array([.04,.1,0.,.06,.03,0.,.02,.01,.06])).min(2)).mean(1)
    return float(candidates[(cost+.015*np.abs(candidates-.56)).argmin()])


def main():
    pairs = {}
    with zipfile.ZipFile(RAW / 'audio_mono-mic.zip') as archive:
        for name,bpm,seq in performances():
            x,s = sf.read(io.BytesIO(archive.read(name+'_mic.wav')),dtype='float32')
            result = prepare(seq,60/bpm,name.endswith('_comp'),x,s)
            if result:
                pairs[guitarset_split(name)+'_gs_'+name] = result
    for f in sorted((RAW/'strums').glob('*.strums')):
        seq = strum_labels(f)
        x,s = sf.read(f.with_name(f.stem+'_line.wav'), dtype='float32')
        result = prepare(seq,estimate([g.t for g in seq]),True,x,s)
        if result:
            pairs[strum_split(f.stem)+'_'+f.stem] = result
    arrays = {}
    for name,(x,y) in pairs.items():
        arrays[name+'_x'] = x
        arrays[name+'_y'] = y
    np.savez(DATA,**arrays)
    for split in ('train','dev','test'):
        rows = [len(x) for n,(x,y) in pairs.items() if n.startswith(split)]
        print(split,len(rows),sum(rows))


if __name__ == "__main__":
    main()
