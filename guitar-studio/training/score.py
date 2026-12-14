"""Count reference gestures with one-to-one nearest onset matching. No playback devices."""
from __future__ import annotations

from collections import Counter
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from studio.listen import analyze
from studio.strings import shapes
from .corpus import Label, RAW, OLD, REPORTS, ROOT, TECH, strum_split, strum_labels
from .simulate import TRAIN_PICKUPS, mixture


def old_benchmark(delta,pickup,ring):
    """Exactly the original 48 kHz eight-stroke construction used for development."""
    from .simulate import string_sample
    sr = 48000
    delay = .011 if delta>=.22 else .007
    audio = np.zeros(round(sr*(8*delta+.32)))
    labels=[]
    for i,name in enumerate("C C G G Am Am F F".split()):
        g = min((grip for grip in shapes() if grip.name==name),
                key=lambda sh:max(sh.frets)-len(sh.notes)*1.1)
        start = .04+i*delta
        labels.append(Label(start,g.notes,tuple(s for s,n in g.strings),delta,int(i%2),g.root,g.quality))
        for k,(s,n) in enumerate(g.strings[::1 if i%2==0 else -1]):
            fret = g.frets[s]
            base = min((0,5,12),key=lambda a:abs(a-fret))
            from .corpus import EGFX
            x,sr = sf.read(EGFX / 'egfx-clean' / f'{pickup}_{6-s}_{base}.wav',frames=96000)
            j = np.argmax(abs(x)>np.max(abs(x))*.05)
            x = x[max(0,j-120):]
            x /= np.sqrt(np.mean(x[:int(sr*.22)]**2))
            step = 2**((fret-base)/12)
            at = int((start+k*delay)*sr)
            stop = int((start+delta*(1 if ring else .72))*sr)
            y = np.interp(np.arange(stop-at)*step, np.arange(len(x)), x)
            y[-int(.02*sr):] *= np.linspace(1,0,int(.02*sr))
            audio[at:stop] += y*.034
    return audio,sr,labels


def score(refs, pred, tolerance=.06):
    out = Counter(refs=len(refs),detected=len(pred))
    occupied=set()
    details = []
    for k,ref in enumerate(refs):
        idx=min((j for j,g in enumerate(pred) if j not in occupied and abs(g.t-ref.t)<tolerance),
                key=lambda j:abs(pred[j].t-ref.t),default=None)
        if idx is None:
            details.append((k,round(ref.t,3),'miss'))
            continue
        occupied.add(idx)
        g=pred[idx]
        out['matched'] += 1
        chord = int(g.multi==ref.multi)
        pitches = ref.pc=={n%12 for n in g.notes}
        direction = (g.up is not None and g.up==bool(ref.direction)) if ref.direction>=0 else True
        out['type'] += chord
        out['chroma'] += int(pitches)
        out['direction'] += int(direction)
        out['both'] += int(direction and pitches and chord)
        if ref.strings:
            out['voicing'] += int(tuple(sorted(g.notes))==tuple(sorted(ref.notes)))
            out['fingering'] += int(g.strings==tuple(zip(ref.strings,ref.notes)))
        if not (chord and pitches and direction):
            details.append((k,round(ref.t,3),ref.notes,g.notes,ref.direction,g.up))
    out['extras'] += len(pred)-len(occupied)
    return out,details


def rates(out):
    denom = max(1,out['refs'])
    num = max(1,out['detected'])
    r = dict(out)
    r['precision'] = round(out['matched']/num,5)
    r['recall'] = round(out['matched']/denom,5)
    r['f1'] = round(2*out['matched']/(denom+num),5)
    for k in ('type','both','chroma','direction','voicing','fingering'):
        if k in out:
            r[k+'_recall'] = round(out[k]/denom,5)
    return r


def legacy(verbose=False,fast=False):
    totals={}
    for delta in (.42,.25,.18,.15,.125,.10):
        out=Counter()
        for source in TRAIN_PICKUPS:
            for ring in (True,False):
                x,s,ref=old_benchmark(delta,source,ring)
                pred=analyze(x,s,capture_paths=False,fast=fast)
                r,d=score(ref,pred)
                out+=r
                if verbose and d:
                    print(delta,source,ring,d[:6])
        print('legacy',delta,dict(out),flush=True)
        totals[str(delta)]=rates(out)
    return totals


def random_test(verbose=False,fast=False):
    totals={}
    for delta in (.19,.125,.10):
        out=Counter()
        for i in range(20):
            x,ref=mixture(115123+i,test=True,seconds=5.,category='strum',fixed_gap=delta)
            pred=analyze(x,12000,capture_paths=False,fast=fast)
            r,d=score(ref,pred,min(.06,delta*.49))
            out+=r
            if verbose and d and i<2:
                print(delta,d[:6])
        print('new pickups',delta,dict(out),flush=True)
        totals[str(delta)]=rates(out)
    return totals


def recordings(split='dev',verbose=False,fast=False):
    totals={}
    for source in ('line','phone'):
        out=Counter()
        for f in sorted((RAW/'strums').glob('*.strums')):
            if strum_split(f.stem)!=split:
                continue
            x,s=sf.read(f.with_name(f.stem+'_'+source+'.wav'),dtype='float32')
            ref=strum_labels(f)
            pred=analyze(x,s,capture_paths=False,fast=fast)
            r,d=score(ref,pred)
            out+=r
            if verbose:
                print(source, f.stem,dict(r),d[:2],flush=True)
        print(source,split,rates(out),flush=True)
        totals[source]=rates(out)
    return totals


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verbose',action='store_true')
    p.add_argument('--fast',action='store_true')
    p.add_argument('--cases',default='legacy,dev')
    args=p.parse_args()
    for k in args.cases.split(','):
        if k=='legacy':
            r=legacy(args.verbose,args.fast)
        elif k=='random':
            r=random_test(args.verbose,args.fast)
        elif k in ('dev','test'):
            r=recordings(k,args.verbose,args.fast)
        else: raise ValueError(k)
        (REPORTS/('strokes_'+k+('_early' if args.fast else '')+'.json')).write_text(json.dumps(r,indent=2))
