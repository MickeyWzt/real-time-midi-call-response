"""Evaluate unheard musicians by onset and pitch. Score strums as gestures, not piano notes."""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import zipfile
import soundfile as sf

from .corpus import guitarset_split, RAW, REPORTS, performances
from .score import score,rates
from studio.listen import analyze


def run(which):
    records={}
    aggregate={'solo':Counter(),'comp':Counter()}
    with zipfile.ZipFile(RAW/'audio_mono-mic.zip') as archive:
        for name,bpm,seq in performances():
            if guitarset_split(name)!=which:
                continue
            x,s=sf.read(io.BytesIO(archive.read(name+'_mic.wav')),dtype='float32')
            y=analyze(x,s,capture_paths=False)
            detail,failures=score(seq,y,.06)
            detail.pop('direction',None)
            detail.pop('both',None)
            records[name]=dict(detail)
            aggregate[name.split('_')[-1]].update(detail)
    goals={k:rates(v) for k,v in aggregate.items()}
    print(goals,flush=True)
    (REPORTS/('guitarset_'+which+'.json')).write_text(json.dumps(dict(summary=goals,recordings=records),indent=1))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['test','dev'])
    run(p.parse_args().split)
