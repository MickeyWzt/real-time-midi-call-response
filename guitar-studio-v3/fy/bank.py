"""Read the two aligned SFZ sample sets once. No samples from a performer."""
import io
import hashlib
import json
import re
import zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal, fft
from .paths import ASSETS, REPORTS

SHA = "f641f5cfd9b58f81e138371892c958154a64c40021c8dfd99fd99b94c23911d0"
COMMIT = "57243cca85277dbcc120ce17c6178032f93c80f3"
NATIVE = 44100
PICKUP = .34


def intonation(x, midi):
    # Track several harmonics. Cutting off large deviations avoids retuning
    # an ambiguous transient to a different partial.
    y = x[round(NATIVE*.075):round(NATIVE*.50)]
    n = 65536
    mag = abs(fft.rfft(y * np.hanning(len(y)), n))
    cents = np.arange(-80, 81)
    h = np.arange(1, 8)
    f = 440*2**((midi-69)/12)
    idx = f*n/NATIVE * 2**(cents[:, None]/1200)*h
    scores = np.interp(idx, np.arange(len(mag)), mag) @ (1/np.sqrt(h))
    return int(cents[scores.argmax()])


def parse(z, prefix, stem):
    src = z.read(prefix+'Programs/'+stem+'.sfz').decode()
    rows = {}
    for g in src.split('<group>')[1:]:
        op = dict(re.findall(r'(\w+)=(\S+)', g.split('<region>')[0]))
        center = int(op.get('pitch_keycenter', '60'))
        for rr, name in enumerate(re.findall(r'sample=(\S+)', g)):
            key = center, (int(op.get('lovel', 1))-1)//32, rr
            fn = prefix+'Samples/'+name.replace('\\', '/')
            if key in rows:
                raise ValueError(key)
            rows[key] = fn
    return rows


def build():
    path = ASSETS/'shiny.zip'
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
            raise ValueError("Archive hash mismatch")
    log, bank = [], {}
    with zipfile.ZipFile(path) as z:
        assert z.comment.decode() == COMMIT
        prefix = z.namelist()[0]
        (ASSETS/'Shinyguitar-LICENSE.txt').write_bytes(z.read(prefix+'LICENSE'))
        for mode in ('one', 'release'):
            a, b = (parse(z, prefix, s+'_'+mode) for s in ('acoustic', 'electric'))
            assert a.keys() == b.keys()
            for key in a:
                m, layer, rr = key
                if m == 37:
                    continue
                def read(fn):
                    y, rate = sf.read(io.BytesIO(z.read(fn)), dtype='float32')
                    assert rate == NATIVE and y.ndim == 1
                    return y
                mic, di = read(a[key]), read(b[key])
                assert len(mic) == len(di)
                x = mic*(1-PICKUP) + di*PICKUP
                x = signal.sosfilt(signal.butter(2, 45, fs=NATIVE, btype='high', output='sos'), x).astype('f')
                x[:24] *= np.linspace(0, 1, 24)
                x[-200:] *= np.linspace(1, 0, 200)
                energy = float(np.sqrt(np.mean(x[:int(.23*NATIVE)]**2)))
                cents = intonation(x, m) if mode=='one' else 0
                log.append(dict(key=key, mode=mode, energy=round(energy,6), cents=cents, seconds=round(len(x)/NATIVE,3)))
                bank[f'{mode}_{m}_{layer}_{rr}'] = x
    dst = ASSETS/'archtop.npz'
    np.savez(dst, **bank)
    doc = dict(archive_sha256=SHA, revision=COMMIT, pickup=PICKUP, records=log)
    (REPORTS/'samples.json').write_text(json.dumps(doc, indent=1),encoding='utf8')
    for mode in ['one','release']:
        a = [r for r in log if r['mode']==mode]
        print(mode, len(a),*[np.percentile([r[k] for r in a],[0,10,50,90,100]) for k in ('cents','energy','seconds')])
        print([r for r in a if abs(r['cents'])>30][:8])


if __name__ == '__main__':
    build()
