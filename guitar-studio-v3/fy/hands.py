"""Learn a small conditional fingering/gesture prior from training performances."""
from collections import Counter
from itertools import product
import json
import zipfile
import numpy as np
from .instrument import OPEN, Pluck
from .paths import GS, MODELS, REPORTS


def fit():
    rows = json.loads((REPORTS/'corpus.json').read_text(encoding='utf8'))['pairs']
    changes = np.ones((3,2,17))
    positions = np.ones((45,6))
    strokes = {2:[],3:[],4:[]}
    examples = 0
    with zipfile.ZipFile(GS/'annotation.zip') as z:
        for r in rows:
            if r['kind']!='gs' or r['split']!='train':
                continue
            for role in ['comp','solo']:
                take = json.loads(z.read(r['name']+'_'+role+'.jams'))
                notes = []
                for a in take['annotations']:
                    if a['namespace']!='note_midi':
                        continue
                    s = int(a['annotation_metadata']['data_source'])
                    for v in a['data']:
                        p = round(v['value'])
                        if OPEN[s]<=p<=OPEN[s]+20:
                            positions[p-40,s] += 1
                            notes.append((v['time'],s,p,v['duration']))
                groups = []
                for a in sorted(notes):
                    if not groups or a[0]-groups[-1][0][0]>.065 or a[1] in {b[1] for b in groups[-1]}:
                        groups.append([])
                    groups[-1].append(a)
                for j,g in enumerate(groups):
                    if role=='comp' and len(g) in strokes:
                        offsets = [round(y[0]-g[0][0],5) for y in sorted(g,key=lambda x:x[1])]
                        if max(offsets)>.004:
                            strokes[len(g)].append(offsets)
                    if role=='solo' and j>=2:
                        prev,cur,nxt = [max(e[2] for e in v) for v in groups[j-2:j+1]]
                        delta = nxt-cur
                        if abs(delta)<=8:
                            changes[1+int(np.sign(cur-prev)),int(g[0][0]-groups[j-1][0][0]>.35),delta+8] += 1
                            examples += 1
    print('transitions',examples,'strokes',{k:len(v) for k,v in strokes.items()})
    np.savez_compressed(MODELS/'hands.npz',intervals=changes/changes.sum(-1,keepdims=True),
                        positions=positions/positions.sum(-1,keepdims=True),
                        **{str(k):np.array(v) for k,v in strokes.items()})


class Hands:
    def __init__(self,seed):
        with np.load(MODELS/'hands.npz',allow_pickle=False) as w:
            self.intervals = w['intervals']
            self.positions = w['positions']
            self.strokes = {k:w[str(k)] for k in (2,3,4)}
        self.rng = np.random.default_rng(seed)
        self.left = 3

    def fingering(self,pitches):
        def cost(grip):
            return sum(.46*abs(p-OPEN[s]-self.left) - .62*np.log(self.positions[p-40,s]) + .06*(p-OPEN[s])
                       for s,p in grip)
        choices = [[(s,p) for s,t in enumerate(OPEN) if 0<=p-t<=13] for p in pitches]
        valid = []
        for shape in product(*choices):
            frets = [p-OPEN[s] for s,p in shape if p>OPEN[s]]
            if (all(a[0]<b[0] for a,b in zip(shape,shape[1:])) and
                    (not frets or max(frets)-min(frets)<=4)):
                valid.append(shape)
        if not valid:
            if len(pitches)==1:
                raise ValueError(pitches)
            return self.fingering(pitches[:-1])
        grip = min(valid,key=cost)
        self.left = np.median([max(1,p-OPEN[s]) for s,p in grip])
        return grip

    def play(self,at,pitches,vel,hold,lead):
        grip = self.fingering(pitches)
        if len(grip)>1:
            bank = self.strokes[len(grip)]
            shifts = bank[self.rng.integers(len(bank))]
        else:
            shifts = [0.]
        notes = []
        for (s,p),offset in zip(grip,shifts):
            bend = ()
            if lead and hold>.4 and p>OPEN[s]:
                # Very light, delayed vibrato on held fretted notes.
                bend = tuple((float(t),float(.079*min(1.,max(0.,t-.17)*5)*np.sin((t-.17)*31)))
                             for t in np.arange(0,hold+.01,.014))
            amp = float(np.clip(vel*self.rng.uniform(.92,1.06)/len(grip)**.37,.08,.91))
            notes.append(Pluck(float(at+offset),int(s),int(p),amp,max(.082,float(hold-offset)),bend))
        return sorted(notes,key=lambda n:n.time)


if __name__=='__main__':
    fit()
