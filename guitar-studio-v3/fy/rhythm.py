"""Voice an accompanying brush using tablatures from the training split."""
from collections import Counter
import json
import zipfile
import numpy as np
from .paths import GS,REPORTS,MODELS
from .instrument import OPEN, Pluck

ROOTS = 'C C# D D# E F F# G G# A A# B'.split()


def fit():
    # Keep actual playable, compact string sets. No copied riff or chord chart.
    counts = Counter()
    rows = json.loads((REPORTS/'corpus.json').read_text(encoding='utf8'))['pairs']
    with zipfile.ZipFile(GS/'annotation.zip') as z:
        for r in rows:
            if r['kind']!='gs' or r['split']!='train':
                continue
            data = json.loads(z.read(r['name']+'_comp.jams'))['annotations']
            chords = next(a for a in data if a['namespace']=='chord' and not a['annotation_metadata']['data_source'])['data']
            notes = []
            for a in data:
                if a['namespace']!='note_midi':
                    continue
                s = int(a['annotation_metadata']['data_source'])
                for n in a['data']:
                    notes.append((n['time'],s,round(n['value'])))
            grouped = []
            for t,s,p in sorted(notes):
                if not grouped or t-grouped[-1][0]>.066:
                    grouped.append((t,{}))
                grouped[-1][1][s]=p
            for t,g in grouped:
                if len(g)<3:
                    continue
                chord = next((c['value'] for c in chords if c['time']<=t<c['time']+c['duration']),None)
                if not chord or ':' not in chord:
                    continue
                name,quality = chord.split(':')
                if quality not in ('maj','min','7') or name not in ROOTS:
                    continue
                root = ROOTS.index(name)
                minor = int(quality=='min')
                allowed = {0,3 if minor else 4,7}
                grip = tuple(sorted((s,p) for s,p in g.items() if (p-root)%12 in allowed))
                if len(grip)<3 or len(grip)>4 or len({p%12 for s,p in grip})<3:
                    continue
                if grip[-1][0]-grip[0][0]>=len(grip):
                    continue
                counts[minor,root,grip]+=1
    table = []
    for chord in range(24):
        options = Counter()
        for (minor,key,shape),count in counts.items():
            if chord//12!=minor:
                continue
            for shift in range(-9,10):
                if (key+shift)%12!=chord%12:
                    continue
                frets = [p+shift-OPEN[s] for s,p in shape]
                if min(frets)<0 or max(frets)>10 or max(frets)-min(frets)>4:
                    continue
                grip = tuple((s,p+shift) for s,p in shape)
                options[grip] += count/(1+.45*abs(shift))
        if not options:
            raise ValueError(chord)
        table.append(options.most_common(12))
    print('observed',len(counts),'shapes',sum(counts.values()),'gestures, adapted',sum(map(len,table)))
    (MODELS/'brush.json').write_text(json.dumps(table),encoding='utf8')


class Brush:
    def __init__(self):
        self.table = json.loads((MODELS/'brush.json').read_text(encoding='utf8'))
        self.last = None

    def sweep(self,hands,chord,at,hold,vel,up):
        if self.last!=chord:
            self.last = chord
            def rank(entry):
                shape,w = entry
                frets = np.array([p-OPEN[s] for s,p in shape])
                return np.log(w+1)-.23*abs(frets.mean()-hands.left)+.44*(shape[0][1]%12==chord%12)
            self.grip = max(self.table[chord],key=rank)[0]
            hands.left = float(np.median([p-OPEN[s] for s,p in self.grip]))
        shape = self.grip[-3:] if up else self.grip
        shifts = hands.strokes[len(shape)]
        legal = shifts[np.all(np.diff(shifts,axis=1)*(-1 if up else 1)>=0,axis=1)]
        legal = legal[(legal.max(1)>.012)&(legal.max(1)<.06)]
        offsets = legal[hands.rng.integers(len(legal))]
        notes = [Pluck(at+float(dt),s,p,float(vel*(1-.18*dt/max(offsets))),
                       max(.095,float(hold-dt))) for (s,p),dt in zip(shape,offsets)]
        return sorted(notes,key=lambda n:n.time)


if __name__=='__main__':
    fit()
