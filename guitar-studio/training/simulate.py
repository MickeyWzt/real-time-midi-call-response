"""Randomized dry guitar mixtures. Development and held-out pickups are disjoint."""
from __future__ import annotations

from functools import lru_cache
import numpy as np
import soundfile as sf
from scipy import signal

from studio.features import SR, change_rate
from studio.strings import shapes, TUNING
from .corpus import Label, EGFX

TRAIN_PICKUPS = ('Bridge', 'Middle', 'Neck')
TEST_PICKUPS = ('Middle-Neck', 'Bridge-Middle')


@lru_cache(200)
def string_sample(pickup, string, fret, rate=SR):
    test = pickup in TEST_PICKUPS
    source = min((2, 7, 15) if test else (0, 5, 12), key=lambda n: abs(n-fret))
    folder = EGFX / ('egfx-check' if test else 'egfx-clean')
    x, sr = sf.read(folder / f'{pickup}_{6-string}_{source}.wav', dtype='float32', frames=96000)
    x = change_rate(x, sr, rate)
    t = int(np.argmax(abs(x) > abs(x).max()*.055))
    x = x[max(0,t-int(.002*rate)):]
    x = x / np.sqrt(np.mean(x[:int(.18*rate)]**2) + 1.e-9)
    return x, 2.**((fret-source)/12)


def pick(x, at, duration, s, note, pickup, gain, rate=SR, modulation=0., tuning=0.):
    start = round(at*rate)
    n = min(round(duration * rate), len(x)-start)
    if n <= 0:
        return
    audio, step = string_sample(pickup, s, note-TUNING[s], rate)
    advance = np.arange(n, dtype='f')
    step *= 2.**(tuning / 12)
    if modulation:
        t = advance / rate
        path = np.interp(t, [0, .10, .34, .55, .82, 1.], [0,0,1,1,0,0]) * modulation
        advance = np.cumsum(2.**(path / 12)) - 1
    z = np.interp(advance*step, np.arange(len(audio)), audio, right=0.)
    k = min(n//2, int(.018*rate))
    if k:
        z[-k:] *= np.linspace(1,0,k)
    x[start:start+n] += z * gain


def mixture(seed, test=False, seconds=9, rate=SR, category=None, fixed_gap=None):
    rng = np.random.default_rng(seed)
    pickup = rng.choice(TEST_PICKUPS if test else TRAIN_PICKUPS)
    library = shapes()
    commons = [g for g in library if g.pos < 6 and len(g.notes)>=4]
    t = rng.uniform(.05, .31)
    audio = np.zeros(int(rate*seconds), 'f')
    labels = []
    kind = category or rng.choice(["strum", "single", "mixed"], p=(.57,.24,.19))
    gap = fixed_gap or rng.choice([.1,.125,.15,.2,.28,.4,.56,.7,.85])
    prev = None
    tuning = rng.uniform(-.22,.22)
    while t < seconds-.24:
        dt = gap if fixed_gap else gap*rng.uniform(.91,1.09)*rng.choice([1., 1., 1., 1., 1.5, 2.])
        amp = rng.uniform(.016, .060)
        if kind == "strum" or (kind=="mixed" and rng.random()<.51):
            grip = prev if prev and rng.random()<.50 else (rng.choice(commons) if rng.random()<.80 else rng.choice(library))
            prev = grip
            up = int(rng.random() < .47)
            strings = list(grip.strings)
            if len(strings) > 4 and rng.random()<.22:
                strings = strings[int(rng.integers(1,len(strings)-2)):]
            sep = rng.uniform(.003, min(.019, .54*dt/(len(strings)-1)))
            for i,(s,n) in enumerate(strings[::-1] if up else strings):
                off = (i*sep + (rng.uniform(-.12,.12)*sep if i else 0.))
                length = max(.047, dt*rng.uniform(.74,1.17)-off)
                pick(audio,t+off,length,s,n,pickup,rng.uniform(.68,1.25)*amp,rate,tuning=tuning)
            labels.append(Label(t, tuple(n for s,n in strings), tuple(s for s,n in strings),
                                dt, up, grip.root, grip.quality,off))
        else:
            s = int(rng.integers(6))
            note = TUNING[s]+int(rng.integers(0,17))
            bend = rng.choice([-3., -2., 1., 2., 3.]) if dt>.37 and rng.random()<.38 else 0.
            pick(audio,t,dt*rng.uniform(.75,1.15),s,note,pickup,amp*1.55,rate,bend,tuning)
            labels.append(Label(t, (note,), (s,), dt))
        t += dt
    if not test and rng.random()<.55:
        audio = np.tanh(audio * rng.uniform(1.,6.))
    if not test and rng.random()<.48:
        for _ in range(3):
            i = int(rng.uniform(.012,.063)*rate)
            audio[i:] += audio[:-i]*rng.uniform(-.20,.23)
    audio *= .76 / max(1.,np.max(abs(audio)))
    return audio, labels
