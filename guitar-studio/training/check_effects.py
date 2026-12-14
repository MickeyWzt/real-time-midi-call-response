"""Stress test isolated pedal notes. Labels are never sent to the listener."""
import json
from collections import defaultdict
import soundfile as sf
import numpy as np

from studio.listen import analyze
from .corpus import RAW, REPORTS


def phrase(effect='BluesDriver'):
    # Original notes, no pitch shifting. Truncate the individual samples with
    # short fades and overlap as if neighboring strings were left ringing.
    pos=[(2,5,.0,.33),(1,3,.31,.30),(1,5,.59,.63),(1,7,1.17,.33),
         (1,5,1.46,.32),(1,3,1.73,.29),(2,5,2.0,1.19)]
    sr=48000
    y=np.zeros(round(sr*3.47),'f')
    for string,fret,t,d in pos:
        x,s=sf.read(RAW / 'effects'/f'{effect}_{string}_{fret}.wav',dtype='float32')
        assert s==sr
        a=max(0,int(np.argmax(abs(x)>.066*max(abs(x))))-168)
        z=x[a:a+round(d*sr)].copy()
        z*=.057/max(1.e-7,np.sqrt(np.mean(z[:6100]**2)))
        z[:64]*=np.linspace(0,1,64)
        z[-2048:]*=np.linspace(1,0,2048)
        start=round(t*sr)
        y[start:start+len(z)]+=z
    return y,sr


def run():
    records=defaultdict(list)
    for row in json.loads((RAW/'effects/manifest.json').read_bytes()):
        x,sr=sf.read(RAW/'effects'/row['file'],dtype='float32')
        notes=analyze(x,sr,capture_paths=False)
        exact=bool(notes) and notes[0].notes==(row['pitch'],)
        records[row['effect']].append(dict(file=row['file'],pitch=row['pitch'],
             detected=[(round(g.t,3),g.notes) for g in notes],first_ok=exact,
             once=exact and len(notes)==1))
    report={}
    for k,rows in records.items():
        counts=dict(total=len(rows),first_ok=sum(g['first_ok'] for g in rows),
                    single_attack=sum(g['once'] for g in rows),
                    extras=sum(max(0,len(g['detected'])-1) for g in rows))
        print(k,counts,flush=True)
        report[k]=dict(**counts,notes=rows)
    (REPORTS/'effects.json').write_text(json.dumps(report,indent=1))


if __name__=='__main__':
    y,sr=phrase()
    sf.write(RAW/'drive.wav',y,sr,subtype='PCM_24')
    run()
