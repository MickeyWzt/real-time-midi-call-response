"""Check actual rendered replies on source recordings. No timbre labels in the engine."""
from __future__ import annotations

from collections import Counter
import json
import numpy as np
import soundfile as sf

from .check_effects import phrase
from .corpus import TECH,REPORTS,EXAMPLES
from .export_examples import fingerprint
from studio.engine import respond, read_audio
from studio.voice import active_level


def compare(x, sr):
    r=respond(x,sr)
    level=20*np.log10(active_level(r.reply,sr)/active_level(x,sr))
    a=fingerprint(x,sr)
    b=fingerprint(r.reply,sr)
    assert np.isfinite(b).all() and abs(r.reply).max()<=.949
    row=dict(band_distance=round(float(np.linalg.norm(a-b)/np.sqrt(2)),5),
             full_scale_fraction=round(r.full_scale,6),
             recovered_from_sustain=bool(r.events[0].articulation=='sustained-chord'),
             active_level_delta_db=round(float(level),2),
             input_events=[g.label for g in r.events],reply_events=[g.label for g in r.plan.gestures],
             peak=round(float(abs(r.reply).max()),4),routes=dict(Counter(k['route'] for k in r.routes)))
    return row,a,b,r


def check_effects():
    order=['Chorus','RAT','Digital Delay','BluesDriver','Hall Reverb','TubeScreamer']
    rows={}
    sources=[]
    replies=[]
    parts=[]
    position=0
    for name in order:
        x,s=phrase(name)
        row,a,b,r=compare(x,s)
        rows[name]=row
        sources.append(a)
        replies.append(b)
        data=r.track('dialogue')
        # Loudness match per pair for the listening file, never per note.
        scale=min(.85/max(.0001,abs(data).max()),.067/active_level(data,s))
        row.update(call_at=round(position/s,4),reply_at=round(position/s+r.describe()['reply_at'],4),
                   gain_for_listening=round(float(scale),5))
        parts.append(data*scale)
        parts.append(np.zeros(round(.72*s),'f'))
        position+=len(parts[-2])+len(parts[-1])
    sf.write(EXAMPLES/'pedals.wav',np.concatenate(parts[:-1]),s,subtype='PCM_24')
    # Rows are generated answers, columns are the six inputs.
    matrix=np.linalg.norm(np.array(replies)[:,None]-np.array(sources)[None,:],axis=2)/np.sqrt(2)
    stats=dict(order=order,rows=rows,reply_x_call_band_distance=matrix.round(5).tolist(),
               closest=[order[i] for i in matrix.argmin(1)],
               own_mean=round(float(np.diag(matrix).mean()),5),
               other_mean=round(float(matrix[~np.eye(len(order),dtype=bool)].mean()),5))
    print('pedals',stats['closest'],stats['own_mean'],stats['other_mean'],flush=True)
    return stats


def acoustic():
    rows={}
    for path in sorted(TECH.glob('*_Test*.wav')):
        x,s=read_audio(path)
        try:
            row,_,_,r=compare(x,s)
        except ValueError as exc:
            rows[path.name]=dict(error=str(exc))
            continue
        rows[path.name]=row
    keep=[r for r in rows.values() if 'error' not in r]
    summary=dict(total=len(rows),rendered=len(keep))
    if keep:
        summary.update(median_band_distance=round(float(np.median([r['band_distance'] for r in keep])),5),
                       p90_band_distance=round(float(np.percentile([r['band_distance'] for r in keep],90)),5),
                       max_peak=max(r['peak'] for r in keep),
                       max_abs_level_change_db=max(abs(r['active_level_delta_db']) for r in keep))
    print('acoustic',summary,flush=True)
    return dict(summary=summary,rows=rows)


if __name__=='__main__':
    doc=dict(scope='Exploratory acoustic checks, not a listener study. The 42 clips include earlier development recordings. Six different real pedal sample sets follow the same constructed seven-pluck sequence.',
             definition='Hellinger distance of 8 octave energies on active frames. Lower = closer distribution only. This metric is sensitive to changes in musical material, and partly targeted by EQ.',
             effects=check_effects(),acoustic=acoustic())
    (REPORTS/'voice.json').write_text(json.dumps(doc,indent=1,ensure_ascii=False),encoding='utf-8')
