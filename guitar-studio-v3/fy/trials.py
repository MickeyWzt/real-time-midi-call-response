"""Offline rehearsal: disjoint clips, same prefix interventions, no hardware."""
import json
import zipfile
import numpy as np
from .ear import SR,BLOCK
from .paths import GS,DUETS,LISTEN,REPORTS
from .data import recording
from .eval import load
from .instrument import save,room
from .jam import export,render
from .live import Monitor
from .jam import Duet

EXAMPLES = [
    (GS/'audio_mono-mic.zip','04_SS3-84-Bb_solo_mic.wav','12-sweep','archtop',True),
    (DUETS,'GuitarDuets/Real/test/demo6/guitar2.wav','09-duet','nylon',False),
    (DUETS,'GuitarDuets/Real/test/demo4/guitar1.wav','13-duet','nylon',False),
    (GS/'audio_mono-mic.zip','04_Rock1-130-A_solo_mic.wav','14-rhythm','archtop',True)]


def interventions(net):
    with zipfile.ZipFile(GS/'audio_mono-mic.zip') as z:
        comp,solo = [recording(z,'04_SS3-84-Bb_'+s+'_mic.wav')[:20*SR] for s in ['comp','solo']]
    prefix = 10*SR
    runs = {}
    stats = {}
    for key,tail in [('continue',comp),('change',solo),('stop',np.zeros_like(comp))]:
        x = comp.copy()
        x[prefix:] = tail[prefix:]
        if key!='continue':
            # Keep a bit-identical prefix, then crossfade for 30 ms.
            a = np.linspace(0,1,int(.03*SR))
            j = slice(prefix,prefix+len(a))
            x[j] = comp[j]*(1-a)+tail[j]*a
        x = np.pad(x,(0,2*SR))
        y,events,ms = render(x,net)
        runs[key]=(x,y)
        later = [d for d in events if 11<=d['at']<20]
        stats[key] = dict(same_prefix=bool(np.array_equal(y[:prefix],runs['continue'][1][:prefix])),
                          lead=sum(d['role']=='lead' for d in later),support=sum(d['role']=='support' for d in later),
                          last=events[-1]['at'],p99_ms=float(np.percentile(ms,99)))
    assert all(v['same_prefix'] for v in stats.values())
    assert stats['stop']['last']<10.4
    assert stats['change']['support']>stats['continue']['support']
    assert stats['continue']['lead']>stats['change']['lead']
    # The callback's output must be identical to step-wise simulation.
    x,y = runs['change']
    live = Monitor(Duet(net),.55)
    out = np.zeros((len(y),1),'f')
    for i in range(0,len(x),BLOCK):
        live.callback(x[i:i+BLOCK,None],out[i:i+BLOCK],BLOCK,None,False)
    stats['callback'] = dict(equal=bool(np.array_equal(y*.55,out[:,0])),overruns=live.deadlines,blocks=len(y)//BLOCK)
    assert stats['callback']['equal']
    # Same downstream gain in all branches. Do not rescale variants independently.
    def panorama(x,y):
        return room(x)*np.array([1,.72])+room(y)*np.array([.49,.69])
    # Split the convolution at the branch. Carry the entire early room tail
    # into each version. Otherwise floating point FFT block rounding can
    # differ by one 16-bit step in the identical prefix.
    early = panorama(*(np.pad(w[:prefix],(0,len(w)-prefix)) for w in runs['continue']))
    parts = []
    for name,(x,y) in runs.items():
        a = early.copy()
        a[prefix:] += panorama(x[prefix:],y[prefix:])
        parts.append(a)
    fixed = .84/max(abs(a).max() for a in parts)
    for (name,(x,y)),a in zip(runs.items(),parts):
        save(LISTEN/f'fork-{name}.wav',a*fixed)
    return stats


if __name__=='__main__':
    net = load()
    results = dict(interventions=interventions(net),clips=[])
    print(results,flush=True)
    for archive,name,stem,inst,brush in EXAMPLES:
        with zipfile.ZipFile(archive) as z:
            x = recording(z,name)
        doc = export(x,LISTEN,stem,net,inst,7,brush)
        results['clips'].append(dict(stem=stem,archive=archive.name,source=name,
                                     guitar=inst,brush=brush,gestures=len(doc['gestures'])))
    (REPORTS/'trials.json').write_text(json.dumps(results,indent=2),encoding='utf8')
