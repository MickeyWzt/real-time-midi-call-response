"""Time-aligned multiresolution log-frequency analysis for onset and direction."""
from __future__ import annotations

from functools import lru_cache
import math
import numpy as np
from scipy import fft, signal

SR, HOP = 12000, 120
FPS = SR // HOP
BANDS = 80
WINDOWS = (360, 960)
FRONT_FRAMES = 4
FUTURE = 6
BACK = 18


def mono(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        return x
    if x.shape[1] == 1:
        return x[:, 0]
    z = x.mean(1)
    sides = (x * x).mean(0)
    if (z*z).mean() < 0.04 * sides.max():
        return x[:, int(sides.argmax())]
    return z


def change_rate(x, sr, target):
    if sr == target:
        return x
    d = math.gcd(sr, target)
    return signal.resample_poly(x, target//d, sr//d, axis=0).astype(np.float32, copy=False)


@lru_cache(4)
def filters(size):
    win = np.hanning(size).astype('f')
    nfft = 1024 if size < 512 else 2048
    bins = .5 * SR * np.arange(nfft//2+1) / (nfft//2)
    center = 440 * 2.0**((np.arange(BANDS)+32-69)/12)
    width = np.maximum(.063 * center, .93 * SR / size)
    tri = np.maximum(0., 1.-np.abs(bins[:, None]-center)/width)
    mat = (tri / np.maximum(1e-8, tri.sum(0))).astype('f')
    return win, nfft, mat


def spectrum(x, at_sr=SR):
    """Output is in 10 ms frames. Future support ends 40 ms past each frame."""
    x = change_rate(mono(x), at_sr, SR)
    length = (len(x)+HOP-1)//HOP
    out = np.empty((length, len(WINDOWS), BANDS), 'f')
    for i, k in enumerate(WINDOWS):
        win, nfft, mat = filters(k)
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, k//2), k)[::HOP][:length]
        for start in range(0, length, 640):
            a = frames[start:start+640]
            spec = np.abs(fft.rfft(a * win, n=nfft, axis=1)) * (4. / k)
            out[start:start+len(a), i] = spec @ mat
    return out


def features(raw):
    z = np.log(np.maximum(raw, np.float32(1.e-7))).reshape(len(raw), -1)
    high = z.max(1, keepdims=True)
    # Only past frames affect the reference amplitude. Keep silence distinguishable.
    peak = np.lib.stride_tricks.sliding_window_view(
        np.pad(high[:, 0], (10, 0), constant_values=-16.), 11).max(1, keepdims=True)
    return (np.clip(z - np.maximum(-10., peak), -7., 0.) + 4.) * .5
