"""Note, chord, slide and dual-pitch regressions with audio as the only input."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

from studio.listen import analyze
from studio.strings import TUNING
from .corpus import TECH, ROOT, REPORTS, EGFX
from .simulate import pick, TEST_PICKUPS


def single():
    results={}
    for folder in ('egfx-clean','egfx-check'):
        rows=json.loads((EGFX/folder/'manifest.json').read_bytes())
        cases=[]
        for row in rows:
            x,s=sf.read(EGFX/folder/row['file'],dtype='float32')
            a=analyze(x,s,capture_paths=False)
            ref=int(row['note'])
            cases.append(dict(file=row['file'],ref=ref,notes=[g.notes for g in a],
                              ok=len(a)==1 and a[0].notes==(ref,)))
        results[folder]=dict(count=len(cases),correct=sum(r['ok'] for r in cases),cases=cases)
        print(folder,len(cases),results[folder]['correct'],[r['file'] for r in cases if not r['ok']][:8],flush=True)
    return results


def triads(folder):
    rows=Counter()
    problems=[]
    for f in sorted(folder.glob('P*_chords_*.wav')):
        annotations=json.loads(f.with_suffix('.jams').read_bytes())['annotations']
        refs=sorted((n['time'],int(round(n['value']))) for a in annotations for n in a['data']
                    if a['namespace']=='note_midi' and n['duration']>=.3)
        groups=[]
        for t,p in refs:
            if not groups or t-groups[-1][0][0]>.35:
                groups.append([])
            groups[-1].append((t,p))
        x,s=sf.read(f,dtype='float32')
        attacks=analyze(x,s,capture_paths=False)
        rows.update(recordings=1,attacks=len(attacks))
        for g in groups:
            ref=sorted(p for t,p in g)
            if len(ref)!=3 or len(set(n%12 for n in ref))!=3:
                rows['skipped']+=1
                continue
            rows['triads']+=1
            t=g[0][0]
            match=next((a for a in attacks if -.10<=a.t-t<=.65),None)
            if match is not None:
                attacks.remove(match)
                rows['matched']+=1
                rows['first_is_chord']+=match.multi
                rows['chroma']+=int({n%12 for n in match.notes}=={n%12 for n in ref})
                rows['exact']+=int(sorted(match.notes)==ref)
            if match is None or sorted(match.notes)!=ref:
                problems.append([f.name,round(t,3),ref,match.notes if match else None])
        rows['unpaired']+=len(attacks)
    print('triads',folder.name,dict(rows),flush=True)
    return dict(total=dict(rows),problems=problems)


def slides():
    data=[]
    extra=0
    for f in sorted((ROOT.parent/'tmp/guitar-tone').glob('*_slide.wav')):
        x,s=sf.read(f,dtype='float32')
        events=analyze(x,s)
        for e in ET.parse(f.with_suffix('.xml')).iter('event'):
            a,b=float(e.findtext('onsetSec')),float(e.findtext('offsetSec'))
            target=int(e.findtext('pitch'))
            delta=int(e.findtext('modulationFrequencyRange'))/100
            group=[g for g in events if a-.1<=g.t<b]
            events=[g for g in events if g not in group]
            note=len(group)==1 and group[0].notes==(target,)
            observed=None
            if note and group[0].pitch_paths:
                steps=[v for t,v in group[0].pitch_paths[0][1] if .62<=t<=.88]
                if steps:
                    observed=round(float(np.median(steps)),3)
            data.append(dict(name=f.name,start=a,notes=[g.notes for g in group],ok=note,ref=target,
                             delta=delta,observed=observed,landed=observed is not None and abs(observed-delta)<=.50))
        extra+=len(events)
    rows=dict(count=len(data),one_start=sum(i['ok'] for i in data),landed=sum(i['landed'] for i in data),extra=extra)
    print('slides',rows,flush=True)
    return dict(total=rows,cases=data)


def double_audio(seed, pickups=TEST_PICKUPS):
    rng=np.random.default_rng(seed)
    a=int(rng.integers(0,5))
    b=int(rng.integers(a+1,min(6,a+3)))
    fret=int(rng.integers(2,14))
    second=int(np.clip(fret+rng.integers(-2,4),2,17))
    low=TUNING[a]+fret
    high=TUNING[b]+second
    pk=pickups[int(rng.integers(0,len(pickups)))]
    x=np.zeros(15000,'f')
    origin=.085
    two=seed%2
    bends=[int(rng.choice([1,2])),int(rng.choice([-1,-2,1,2])) if two else 0]
    if seed%4==0:
        bends.reverse()
    times=[origin, origin+rng.uniform(.003,.014)]
    for s,p,d,t in zip((a,b),(low,high),bends,times):
        pick(x,t,1.01,s,p,pk,rng.uniform(.031,.068),12000,modulation=d)
    return x,(low,high),bends,times


def doubles(base=789512,n=120):
    groups={'one_moving':Counter(),'both_moving':Counter()}
    cases=[]
    for i in range(base,base+n):
        x,notes,bends,times=double_audio(i)
        seq=analyze(x,12000)
        key='both_moving' if i%2 else 'one_moving'
        r=groups[key]
        r['count']+=1
        match=len(seq)==1 and seq[0].notes==notes and len(seq[0].pitch_paths)==2
        observed=[]
        if match:
            r['start_notes']+=1
            errs=[]
            for (s,trace),d,at in zip(seq[0].pitch_paths,bends,times):
                tt,v=np.array(trace).T
                queries=np.linspace(.038,.94,50)
                expected=np.interp(queries,[0,.10,.34,.55,.82,1.],[0,0,d,d,0,0])
                actual=np.interp(queries+at-seq[0].t,tt,v)
                errs.append(float(np.mean(abs(actual-expected))))
                observed.append(round(float(np.median(actual[(queries>=.38)&(queries<=.52)])),3))
            r['plateau_both']+=int(max(abs(np.asarray(observed)-bends))<=.5)
            r['trajectory_both']+=int(max(errs)<=.35)
        cases.append(dict(seed=i,ref=notes,interval=notes[1]-notes[0],bends=bends,detected=[g.notes for g in seq],
                          observed=observed,mean_absolute_error=errs if match else None))
    print('double',groups,flush=True)
    return dict(total=groups,cases=cases)


if __name__=='__main__':
    out=dict(single=single(),slide=slides(),double=doubles(),holdout=triads(TECH/'holdout'))
    (REPORTS/'notes.json').write_text(json.dumps(out,indent=1))
