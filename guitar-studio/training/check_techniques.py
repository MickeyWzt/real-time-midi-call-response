"""Check isolated techniques on full recordings. Audio is for local evaluation only."""
from collections import Counter
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf
from scipy import signal
from studio.listen import analyze
from .corpus import RAW,REPORTS,ROOT


def recorded(files,kind):
    total=Counter()
    rows=[]
    for path in files:
        audio,sr=sf.read(path,dtype='float32')
        # No segmentation or event labels are given to the listener.
        seq=analyze(audio,sr)
        labels=list(ET.parse(path.with_suffix('.xml')).iter('event'))
        total.update(files=1,events=len(labels),detected=len(seq))
        for e in labels:
            t0=float(e.findtext('onsetSec'))
            end=float(e.findtext('offsetSec'))
            pitch=int(e.findtext('pitch'))
            seen=[g for g in seq if t0-.10<=g.t<end]
            seq=[g for g in seq if g not in seen]
            ok=len(seen)==1 and seen[0].notes==(pitch,) and abs(seen[0].t-t0)<=.10
            right=ok and seen[0].articulation==kind+'-like'
            total.update(one_correct=int(ok),right_description=int(right),surplus=sum(1 for g in seen[1:]))
            rows.append(dict(file=path.name,t=t0,end=end,pitch=pitch,once=ok,described=right,
                             detected=[(round(g.t,4),g.notes,g.articulation) for g in seen]))
        total['outside']+=len(seq)
    print(kind,dict(total),flush=True)
    return dict(total=dict(total),events=rows)


def noise():
    # Negative controls with a strong artificial gate opening/closing.
    rows=[]
    rng=np.random.default_rng(719817)
    for sr in (44100,48000):
        t=np.arange(sr*3)/sr
        hum=2*np.pi*t
        cases={'quiet':t*0,'mains50':.033*np.sin(50*hum),'mains60':.033*np.sin(60*hum)+.014*np.sin(120*hum),
               'clicks':(.060*(np.remainder(t,.43)<.0015))}
        for q in (0.,.65,.92,.985):
            x=signal.lfilter([1.],[1.,-q],rng.normal(0,.035,len(t)))
            cases['noise_'+str(q)]=x*(.02/x.std())
        for k,x in cases.items():
            for mode,y in [('direct',x),('gate',x*(t>.18)*(t<2.66))]:
                events=analyze(y,sr,capture_paths=False)
                rows.append(dict(name=k,mode=mode,sr=sr,detected=[(round(g.t,3),g.label) for g in events]))
    total=dict(cases=len(rows),unwanted_replies=sum(bool(d['detected']) for d in rows))
    print('controls',total,flush=True)
    return dict(total=total,cases=rows)


def run(args):
    base=RAW/'idmt_eval'
    paths={'bend':sorted(base.glob('*bending.wav')),'vibrato':sorted(base.glob('*vibrato*.wav')),
           'slide':sorted((ROOT.parent/'tmp/guitar-tone').glob('*_slide.wav'))}
    for key,files in paths.items():
        if len(files)!=3:
            raise ValueError(f'Missing local evaluation material for {key}.')
    results={k:recorded(files,k) for k,files in paths.items()}
    results['negative']=noise()
    (REPORTS/(args.name+'.json')).write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='techniques')
    run(p.parse_args())
