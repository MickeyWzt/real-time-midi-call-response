"""Audio in, audio out. No reference answer, file ID, beat or role enters Duet."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from .ear import Ear,at48,BLOCK,SR,HZ
from .cpu import Policy
from .paths import LISTEN
from .instrument import room,match,save,Strings
from .music import Decoder


class Duet:
    """At time t, feed exactly the human audio from [t-40 ms,t).
    The dry block already sent to the output is returned for offline capture.
    The next block is available as .pending. The prediction starts at t+40 ms.
    """
    def __init__(self,model=None,instrument='nylon',seed=7,brush=False):
        self.model = model
        self.cpu = Policy() if model is None else None
        self.synth = Strings(instrument)
        self.decoder = Decoder(seed,brush)
        self.ears = (Ear(),Ear())
        self.state = None
        self.pending = self.synth.block(BLOCK)
        self.frames = 0

    def step(self,pcm):
        if pcm.shape!=(BLOCK,) or not np.isfinite(pcm).all():
            raise ValueError('expected 1920 finite mono samples, 48 kHz')
        played = self.pending
        feat = np.stack([e.push(x) for e,x in zip(self.ears,(pcm,played))])
        self.frames += 1
        if self.cpu is not None:
            out,role,hear = self.cpu.step(feat[:,0])
        else:
            import torch
            with torch.inference_mode():
                y,role,hear,self.state = self.model(torch.from_numpy(feat[None]),self.state,stream=True)
                out = y[0,0,0].sigmoid().numpy()
                role = float(role[0,0,0].sigmoid())
                hear = hear[0,0,0].sigmoid().numpy()
        db = float(feat[0,0,-2]*25-48)
        rise = float(feat[0,0,-6:-2].max())
        notes = self.decoder.advance(self.frames/HZ,out,role,hear,db,rise)
        for n in notes:
            self.synth.add(n)
        self.pending = np.tanh(self.synth.block(BLOCK)*.88)
        return played


def render(x, model=None, instrument='nylon', seed=7, brush=False):
    duet = Duet(model,instrument,seed,brush)
    y = []
    ms = []
    for frame in x.reshape(-1,BLOCK):
        t = time.perf_counter()
        y.append(duet.step(frame))
        ms.append((time.perf_counter()-t)*1000)
    return np.concatenate(y),duet.decoder.log,ms


def mix(x,y):
    # This room and matched listening level are applied only for presentation.
    # The performer hears its dry PCM. This mix is for offline listening.
    return _combine(*match([room(x),room(y)]))


def _combine(person,ai):
    # Keep the previous average gain and relative level, now shared by both ears.
    together = .865*(person + .86*ai)
    gain = min(1.,.84/abs(together).max())
    return together*gain


def export(x,folder,stem,model=None,instrument='nylon',seed=7,brush=False):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    x = np.pad(x.astype('f'),(0,(-len(x))%BLOCK+40*BLOCK))
    y,log,ms = render(x,model,instrument,seed,brush)
    if not log:
        raise ValueError('No response. Check the volume and use a clean guitar recording.')
    a,b = match([room(x),room(y)])
    wav = save(folder/(stem+'.wav'),_combine(a,b))
    save(folder/(stem+'-human.wav'),a)
    save(folder/(stem+'-ai.wav'),b)
    data = dict(audio=wav,instrument=instrument,seed=seed,brush=brush,ms_p50_p95_p99_max=np.percentile(ms,[50,95,99,100]).tolist(),
                gestures=log)
    (folder/(stem+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('--instrument',choices=['nylon','steel','archtop'],default='nylon')
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--brush',action='store_true')
    p.add_argument('--out',type=Path,default=LISTEN/'local')
    args = p.parse_args()
    x,sr = sf.read(args.file,dtype='float32')
    if len(x)<sr*2:
        p.error('Give the player at least two seconds.')
    # Separate session path to avoid overwriting earlier takes and source files.
    directory = args.out/str(time.time_ns())
    result = export(at48(x,sr),directory,'duet',instrument=args.instrument,seed=args.seed,brush=args.brush)
    print(directory/result['audio']['file'],len(result['gestures']),'gestures')


if __name__=='__main__':
    main()
