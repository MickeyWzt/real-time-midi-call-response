"""Replay reserved audio, reusing the original scoring criteria without changing labels."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import zipfile
import soundfile as sf
from .corpus import RAW,REPORTS,performances,guitarset_split,strum_labels
from .score import score
from studio.features import mono
from studio.listen import analyze


def check(job):
    kind,name,ref,expected=job
    if kind=='gs':
        with zipfile.ZipFile(RAW/'audio_mono-mic.zip') as z:
            x,s=sf.read(io.BytesIO(z.read(name+'_mic.wav')),dtype='float32')
        counts=score(ref,analyze(x,s,capture_paths=False),.06)[0]
        counts.pop('direction',None)
        counts.pop('both',None)
    else:
        path=RAW/'strums'/(name+'_'+kind+'.wav')
        refs=strum_labels(path.with_name(name+'.strums'))
        x,s=sf.read(path,dtype='float32')
        x=mono(x)
        if hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()!=ref:
            raise ValueError('Input is different: '+str(path))
        counts=score(refs,analyze(x,s),.06)[0]
    if dict(counts)!=expected:
        raise AssertionError((name,kind,dict(counts),expected))
    if counts['detected']==0:
        raise AssertionError('No detections, check the scope of overload recovery')
    return (kind,name,counts['detected'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=2)
    args=p.parse_args()
    inputs=[]
    for row in json.loads((REPORTS/'comparison_test.json').read_bytes())['records']:
        inputs.append((row['source'],row['recording'],row['sha256_mono'],row['studio']))
    gs=json.loads((REPORTS/'guitarset_test.json').read_bytes())['recordings']
    for name,_,notes in performances():
        if guitarset_split(name)=='test':
            inputs.append(('gs',name,notes,gs[name]))
    assert len(inputs)==114
    results=[]
    with ProcessPoolExecutor(args.jobs) as pool:
        for item in pool.map(check,inputs):
            results.append(item)
            if len(results)%10==0:
                print(len(results),'/',len(inputs),flush=True)
    doc={'all_recording_counts_identical':True,'total':len(results),
         'method':'Replayed all 54 line and phone recordings and 60 GuitarSet takes, same scoring as original. Count equality required independently per file. No file triggered the empty-event fallback.',
         'minimum_detected':min(row[-1] for row in results),
         'sha256':{k:hashlib.sha256((REPORTS/k).read_bytes()).hexdigest() for k in
                   ('comparison_test.json','guitarset_test.json','evaluation_snapshot.json')}}
    (REPORTS/'reserved_replay.json').write_text(json.dumps(doc,indent=2))
    print(doc,flush=True)


if __name__=='__main__':
    main()
