"""Offline controlled role change. One microphone track at a time."""
import argparse
import json
import zipfile
from collections import Counter
import numpy as np
from .ear import SR
from .paths import GS,LISTEN,REPORTS
from .data import recording
from .eval import load
from .jam import export


def source(key,changes):
    with zipfile.ZipFile(GS/'audio_mono-mic.zip') as z:
        x,y = [recording(z,f'{key}_{mode}_mic.wav') for mode in ('comp','solo')]
    end = min(len(x),len(y))
    weight = np.zeros(end,dtype='f')
    width = int(.035*SR)
    for t in changes:
        j = int(t*SR)
        weight[j-width:j] = np.linspace(weight[j-1],1-weight[j-1],width)
        weight[j:] = 1-weight[j]
    audio = x[:end]*(1-weight)+y[:end]*weight
    audio[-int(.06*SR):] *= np.linspace(1,0,int(.06*SR))
    return audio


def show(key,changes,name,model,instrument):
    x = source(key,changes)
    doc = export(x,LISTEN,name,model,instrument)
    print(name,key,doc['audio'],np.round(doc['ms_p50_p95_p99_max'],2))
    print('roles',Counter(d['role'] for d in doc['gestures']))
    for d in doc['gestures']:
        print(f"{d['at']:.2f} {d['role'][0]} {d['chord']:3} {d['attack']:.2f}", [n['pitch'] for n in d['notes']])
    return dict(key=key,changes=changes,file=name,instrument=instrument)


if __name__=='__main__':
    model = load()
    shots = [show(k,c,name,model,inst) for k,c,name,inst in [
        ('04_SS3-84-Bb',[11.43,22.86,34.28],'05-nylon','nylon'),
        ('04_Rock1-90-C#',[10.667,21.333],'06-rock','nylon'),
        ('04_BN3-119-G',[8.07,16.13,24.2],'07-bossa','steel')]]
    (REPORTS/'demo-2.json').write_text(json.dumps(shots,indent=2),encoding='utf8')
