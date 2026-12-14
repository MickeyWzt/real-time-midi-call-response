"""Low-latency onset, number of strings, sweep direction and pitch-class heads."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit

from .features import BACK, FRONT_FRAMES, FUTURE, features, spectrum

WEIGHTS = Path(__file__).resolve().parents[1] / 'models' / 'ear.npz'
LOOKAHEAD_MS = (FRONT_FRAMES + FUTURE) * 10


class Ear:
    """Inference using small matrix multiplies. Parameter files contain arrays only."""

    def __init__(self, path=WEIGHTS):
        self.layers = []
        with np.load(path, allow_pickle=False) as check:
            self.future = int(check['future'].item()) if 'future' in check else FUTURE
            self.back = FUTURE+BACK-self.future
            self.lookahead_ms = (self.future + FRONT_FRAMES)*10
            for i, d in enumerate(check['dilations']):
                weight = check[f'w{i}']
                k = weight.shape[2]
                w = weight.transpose(2,1,0).reshape(-1,weight.shape[0]).copy()
                self.layers.append((int(d), k, w, check[f'b{i}']))

    def logits(self, x, pad=True):
        if pad:
            x = np.pad(x, ((self.back,self.future), (0,0)), constant_values=-1.5)
        for idx, (d, k, mat, bias) in enumerate(self.layers):
            if k > 1:
                n = len(x)-(k-1)*d
                x = np.concatenate([x[i*d:i*d+n] for i in range(k)], axis=1)
            x = x @ mat + bias
            if idx+1 < len(self.layers):
                x *= expit(x)
        return x

    def predict(self, audio, rate):
        x = features(spectrum(audio,rate))
        return expit(self.logits(x))


@lru_cache(1)
def ear():
    return Ear()


@lru_cache(1)
def contact():
    return Ear(WEIGHTS.with_name("contact.npz"))
