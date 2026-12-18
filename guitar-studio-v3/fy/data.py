"""Paired microphone streams and targets. No target or label enters the audio features."""
import hashlib
import io
import json
import re
import time
import zipfile
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks
from .ear import at48, features, SR, BLOCK, HZ, BINS, PITCHES
from .paths import GS, DUETS, WORK, REPORTS

PAIRS = WORK/'pairs'
# All takes of these arrangements are absent from training.
HELD = ('BN3-154-E','Funk3-112-C#','Jazz3-150-C','Rock3-148-C','SS3-98-C')
FILES = {GS/'annotation.zip':'b39b78e63d3446f2e54ddb7a54df9b10',
         GS/'audio_mono-mic.zip':'275966d6610ac34999b58426beb119c3',
         DUETS:'b4f03550a01f1dd35b9b3c258702b982'}
# Columns 0-4: gesture onset, multi-string brush, duration, level, pitch class.
# 5..49: currently active notes. 50..61: next gesture's pitch classes.
T = 5+PITCHES
SIZE = T+12


def recording(z, name):
    x, rate = sf.read(io.BytesIO(z.read(name)),dtype='float32')
    return at48(x,rate)


def target(annotation, x, n):
    # Group near-coincident plucks into an indivisible gesture, once per string.
    y = np.zeros((n,SIZE),'f')
    notes = []
    for layer in annotation['annotations']:
        if layer['namespace']!='note_midi':
            continue
        s = int(layer['annotation_metadata']['data_source'])
        for ann in layer['data']:
            t, p, d = ann['time'],round(ann['value']),ann['duration']
            if 40<=p<40+PITCHES and 0<=t<n/HZ:
                notes.append((t,p,s,d))
                # Frame ending at (i+1)*40 ms. Spectral center is 60 ms behind.
                lo = max(0,round(t*HZ+.5))
                hi = max(lo+1,round((t+d)*HZ+.5))
                y[lo:hi,5+p-40] = 1
    groups = []
    for a in sorted(notes):
        if not groups or a[0]-groups[-1][0][0]>.066 or any(b[2]==a[2] for b in groups[-1]):
            groups.append([])
        groups[-1].append(a)
    for g in groups:
        j = int(g[0][0]*HZ)
        h = max(a[1] for a in g)
        y[j,:5] = 1, len(g)>1, min(1.6,np.median([a[3] for a in g])), 0, h%12
        for _,p,s,d in g:
            y[j,T+p%12] = 1.
    return y


def pseudo(f):
    # Weak timing targets only. The detector may see local future when labeling,
    # never during model input. No role/pitch labels for the acoustic duets.
    flux = f[:,BINS:BINS*2].mean(1)
    attack = f[:,BINS*2:BINS*2+4].max(1)
    novelty = flux*7 + .42*np.maximum(attack,0)
    ok = f[:,-2]>np.percentile(f[:,-2],72)-.80
    peaks = find_peaks(novelty*ok, distance=3, prominence=.32, height=.41)[0]
    y = np.zeros((len(f),SIZE),'f')
    y[np.maximum(0,peaks-1),0] = 1.
    return y


def pair(meta, name, split, kind, src, ann=None):
    n = min(map(len,src))//BLOCK
    if abs(len(src[0])-len(src[1]))>SR*.25:
        raise ValueError(name)
    if np.array_equal(src[0],src[1]):
        return dict(excluded=name, reason='identical decoded PCM')
    if n<128:
        raise ValueError(name)
    feat = np.stack([features(x[:n*BLOCK]) for x in src])
    y = np.stack([target(ann[k],x,n) if ann else pseudo(feat[k]) for k,x in enumerate(src)])
    for k in range(2):
        # Relative level at and just after a gesture. Teacher only.
        db = feat[k,:,-2]*25-48
        peak = np.maximum(db,np.r_[db[1:],db[-1]])
        y[k,:,3] = np.clip(.65+(peak-np.percentile(peak,75))/30,.1,1.)
    row = dict(id=len(meta),name=name,split=split,kind=kind,frames=n,
               gestures=y[:,:,0].sum(1).astype(int).tolist())
    np.savez(PAIRS/f"{row['id']}.npz",x=feat,y=y)
    meta.append(row)


def prepare():
    start = time.time()
    PAIRS.mkdir(exist_ok=True)
    for file, digest in FILES.items():
        with file.open('rb') as f:
            if hashlib.file_digest(f,'md5').hexdigest()!=digest:
                raise ValueError(f'bad upstream archive: {file}')
    print('3 source checksums OK',flush=True)
    rows, exclusions = [], []
    with zipfile.ZipFile(GS/'annotation.zip') as labels, zipfile.ZipFile(GS/'audio_mono-mic.zip') as z:
        for file in sorted(labels.namelist()):
            if not file.endswith('_comp.jams'):
                continue
            key = file[:-10]
            who, title = key.split('_')
            split = {'04':'dev','05':'test'}.get(who,'train')
            if title in HELD and who!='05':
                split = 'unused'
            names = [key+'_'+j for j in ('comp','solo')]
            src = [recording(z,k+'_mic.wav') for k in names]
            ann = [json.loads(labels.read(k+'.jams')) for k in names]
            bad = pair(rows,key,split,'gs',src,ann)
            if bad:
                exclusions.append(bad)
            if len(rows)%30==0:
                print(who,len(rows),int(time.time()-start),'s',flush=True)
    with zipfile.ZipFile(DUETS) as z:
        for path in sorted(z.namelist()):
            if not(path.startswith('GuitarDuets/Real/') and path.endswith('/guitar1.wav')):
                continue
            name = path.split('Real/')[1].rsplit('/',1)[0]
            song = re.sub(r' (2nd|3rd)$','',name)
            split = 'test' if name.startswith('test/') else ('dev' if song in ('Valses Poeticos 3','Summer Garden 1') else 'train')
            src = [recording(z,path.replace('guitar1.wav',k)) for k in ('guitar1.wav','guitar2.wav')]
            bad = pair(rows,name,split,'duet',src)
            if bad:
                exclusions.append(bad)
            if len(rows)%5==0:
                print(name,len(rows),int(time.time()-start),'s',flush=True)
    report = dict(upstream={f.name:v for f,v in FILES.items()}, excluded=exclusions,
                  held_arrangements=HELD, pairs=rows)
    (REPORTS/'corpus.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    for k in ('gs','duet'):
        for split in ('train','dev','test'):
            group = [r for r in rows if r['kind']==k and r['split']==split]
            print(k,split,len(group),round(sum(r['frames'] for r in group)/HZ,1),
                  sum(sum(r['gestures']) for r in group))
    print('excluded',exclusions,flush=True)


if __name__=='__main__':
    prepare()
