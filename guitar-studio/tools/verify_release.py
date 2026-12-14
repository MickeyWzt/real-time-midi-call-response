"""Assemble an auditable release record from the measurements in this workspace."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

BASE=Path(__file__).resolve().parents[1]
REPORTS=BASE/'reports'


def read(name):
    return json.loads((REPORTS/(name+'.json')).read_bytes())


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check():
    files=sorted([*BASE.glob('models/*.npz'),*BASE.glob('studio/*.py'),*BASE.glob('ui/*.*')])
    runtime={f.relative_to(BASE).as_posix():sha(f) for f in files}
    initial=read('evaluation_snapshot')['sha256']
    changed=sorted(k for k in initial if initial[k]!=runtime.get(k))
    assert all(k in {'studio/__main__.py','studio/live.py','studio/engine.py','studio/listen.py'} for k in changed)
    assert set(k for k in runtime if k.startswith('models/'))==set(k for k in initial if k.startswith('models/'))
    assert len([k for k in runtime if k.startswith('models/')])==6
    assert runtime==read('release_snapshot')['sha256']
    for name,digest in read('comparison_test')['bridge_sha256'].items():
        assert sha(BASE/'training/reference'/name)==digest
    reserved=read('reserved_replay')
    assert reserved['all_recording_counts_identical'] and reserved['total']==114
    assert all(sha(REPORTS/k)==v for k,v in reserved['sha256'].items())
    sweep=read('comparison_test')
    counts=sweep['summary']
    assert len(sweep['records'])==54
    for channel in ('line','phone'):
        raw=[r for r in sweep['records'] if r['source']==channel]
        assert len(raw)==27 and len({r['recording'] for r in raw})==27
        for system in ('bridge','studio'):
            data=counts[channel][system]
            for metric in ('refs','matched','detected','both','chroma','direction'):
                assert sum(r[system].get(metric,0) for r in raw)==data[metric]
            assert data['refs']==3721
    assert len(read('guitarset_test')['recordings'])==60

    phrases=read('examples')
    assert len(phrases)==11
    routes=0
    for k,value in phrases.items():
        folder=BASE/'examples'/k
        summary=json.loads((folder/'performance.json').read_bytes())
        assert summary['instrument']=='current recording'
        assert len(value['response'])==len(summary['audio_routes'])
        assert all(0<=row['source']<len(value['call']) for row in summary['audio_routes'])
        assert value['new']['peak']<=.949
        assert all((folder/(name+'.wav')).stat().st_size>44 for name in ('input','reply','dialogue'))
        routes+=len(value['response'])
    voices=read('voice')
    pedal=voices['effects']
    assert len(pedal['order'])==6
    assert voices['acoustic']['summary']['rendered']==42
    assert sorted(n for n,r in voices['acoustic']['rows'].items() if r['recovered_from_sustain'])==['F_Test1.wav','G_Test1.wav']
    auto,manual=read('stream')['cases'],read('stream_manual')['cases']
    assert len(auto)==9 and len(manual)==3
    assert all(r['stop_reason']=='manual' for r in manual)
    assert all(r['stop_reason']=='pause' and r['pause_ms']==260 for r in auto)
    assert all(r['max_difference']==0 and not r['buffer_flags'] and not r['dropped'] for r in auto+manual)
    assert all(r['call']==phrases[r['example']]['call'] for r in auto+manual)
    times=[r['estimated_quiet_to_buffer_ms'] for r in auto]
    grid=read('rolling')
    assert len(grid)==22 and all(r['identical'] for r in grid)
    assert len(read('ui'))==9 and read('workspace')['tests']>=25
    assert len([p for p in BASE.glob('examples/*/compare.wav')])==5
    assert len([p for p in BASE.glob('examples/*/input.wav')])==11
    params=sum(read(f.stem)['parameters'] for f in REPORTS.glob('*_fit.json'))
    assert params==659966
    record=dict(scope='Local verification. No microphone, listening study, or physical round-trip test.',
                frozen_model_count=6,total_parameters=params,reserved_recording_counts_identical=114,
                examples=len(phrases),source_routes_checked=routes,
                pedal_own_closest=sum(a==b for a,b in zip(pedal['order'],pedal['closest'])),
                auto=dict(blocks=sum(r['blocks'] for r in auto),minimum_ms=min(times),
                          median_ms=statistics.median(times),maximum_ms=max(times)),
                manual=dict(blocks=sum(r['blocks'] for r in manual),
                            after_gate_to_buffer_ms=[r['after_gate_to_buffer_ms'] for r in manual]),
                rolling_equivalence=22,tests=read('workspace')['tests'],ui=len(read('ui')))
    expected=read('validation')
    for key,value in record.items():
        assert value==expected[key],key
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    check()
