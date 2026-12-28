"""Match the loudness after gating and quantization, by whole-take faders only."""
from __future__ import annotations
import numpy as np
from fy.instrument import loudness


def pcm16(y):
    return np.floor(y*32768.).clip(-32768.,32767.).astype('f')/32768.


def matched(waves,target=-18.5):
    if not waves:raise ValueError('empty playlist')
    def measure(y):
        try:return loudness(y)
        except ValueError:
            # Keep the original relative dynamics if the entire take is
            # under the absolute gate. A true zero signal is still invalid.
            peak=float(np.max(abs(y)))
            if peak<1.e-9 or not np.isfinite(peak):raise
            reference=.47/peak
            return loudness(y*reference)-20.*np.log10(reference)
    original=np.array([measure(y) for y in waves])
    peaks=np.array([np.max(abs(y)) for y in waves])
    limit=20.*np.log10(.808/peaks)
    goal=min(target,float(np.min(original+limit)))
    # The -70 LUFS absolute gate can admit different quiet frames after
    # scaling. Measure the quantized samples again, never compress a phrase.
    for attempt in range(10):
        gain=goal-original
        for _ in range(6):
            if np.any(gain>limit+.0001):break
            out=[pcm16(y*float(10.**(.05*g))) for y,g in zip(waves,gain,strict=True)]
            measured=np.array([loudness(z) for z in out])
            if np.max(abs(measured-goal))<.005:return out
            gain+=goal-measured
        goal-=.17
    raise ValueError('整段响度未能可靠对齐，请选择静音更少的一段录音。')
