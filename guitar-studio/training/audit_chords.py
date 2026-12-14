"""Post-evaluation diagnostic of the worst file. No relabelling or model calls."""
from __future__ import annotations

import json
from itertools import groupby
import numpy as np
from scipy.signal import find_peaks
import soundfile as sf

from .corpus import RAW, REPORTS

NAMES = 'C C# D Eb E F F# G Ab A Bb B'.split()


def peaks(wave, sr, t):
    frame = wave[round((t+.055)*sr):round((t+.25)*sr)]
    n = 65536
    mag = abs(np.fft.rfft(frame*np.hanning(len(frame)), n))
    loc = find_peaks(mag)[0]
    loc = loc[(loc*sr/n >= 74) & (loc*sr/n <= 490)]
    idx = loc[np.argsort(-mag[loc])[:6]]
    notes = np.rint(69+12*np.log2(idx*sr/n/440)).astype(int)
    return [(NAMES[k%12]+str(k//12-1),round(float(i*sr/n),2)) for i,k in zip(idx,notes)]


def run():
    path = RAW/'strums'/'recording_4027.strums'
    rows = [r.split() for r in path.read_text().splitlines() if r.strip()]
    report = {'recording':path.stem,
              'purpose':'Post-hoc inspection only. All labels and all denominators in comparison_test remain unchanged.',
              'method':'55-250 ms from each label, Hann, strongest 6 local spectral peaks at 74-490 Hz, rounded A440. Peaks include harmonics and carryover. They are not a transcription.',
              'events':len(rows),'channels':{}}
    for channel in ['line','phone']:
        x,sr = sf.read(path.with_name(f'{path.stem}_{channel}.wav'))
        if x.ndim == 2:
            x = x.mean(1)
        pieces = []
        for chord, rowgen in groupby(rows, key=lambda r:r[2]):
            group = list(rowgen)
            values = [peaks(x,sr,float(t)) for t,d,label in group]
            occurrences = {name:sum(name in {p[:-1] for p,hz in v} for v in values) for name in NAMES}
            pieces.append(dict(label=chord,start=round(float(group[0][0]),3),count=len(group),
                               first_peaks_hz=values[0],
                               top6_contains_in_n_strokes={k:v for k,v in occurrences.items() if v}))
        report['channels'][channel] = pieces
        print(channel,[(row['label'],row['count'],row['top6_contains_in_n_strokes']) for row in pieces[:2]])
    (REPORTS/'label_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    run()
