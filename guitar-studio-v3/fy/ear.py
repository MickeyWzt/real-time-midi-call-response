"""Streaming features. A row ending at t consumes PCM strictly before t."""
import math
import numpy as np
from scipy import fft, signal

SR = 48000
HZ = 25
BLOCK = SR//HZ
STEP = BLOCK//4
WIN = STEP*3
BINS = 72
PITCHES = 45
F = BINS*2 + 6
_SOS = signal.butter(6,5100,fs=SR,output='sos')
_TAPER = signal.windows.hann(WIN,sym=False).astype('f')
_FREQ = 440*2**((np.arange(36,36+BINS)-69)/12)*2048/12000
_IDX = _FREQ.astype(int)
_FRAC = (_FREQ-_IDX).astype('f')


def at48(x, rate):
    """Causal polyphase FIR. Keep the small group delay rather than reading ahead."""
    if x.ndim==2:
        x = x.mean(1)
    if rate==SR:
        return x.astype('f',copy=False)
    g = math.gcd(SR,rate)
    up, down = SR//g, rate//g
    n = max(up,down)
    if n>4096:
        raise ValueError('Please use 44.1 or 48 kHz')
    h = signal.firwin(20*n+1,1/n,window=('kaiser',6)).astype('f')*up
    return signal.upfirdn(h,x.astype('f'),up,down)[:len(x)*up//down]


class Ear:
    def __init__(self):
        self.zi = np.zeros((len(_SOS),2))
        self.prev = np.zeros(WIN-STEP,'f')
        self.last = np.zeros(BINS,'f')
        self.db = -80.

    def push(self, mono):
        if mono.ndim!=1 or not len(mono) or len(mono)%BLOCK:
            raise ValueError('expected whole 40 ms mono frames')
        low, self.zi = signal.sosfilt(_SOS, mono, zi=self.zi)
        x = np.concatenate([self.prev, low[::4].astype('f')])
        self.prev = x[-(WIN-STEP):].copy()
        buf = np.lib.stride_tricks.sliding_window_view(x,WIN)[::STEP]
        a = abs(fft.rfft(buf*_TAPER,2048,axis=1))
        mag = (1-_FRAC)*a[:,_IDX]+_FRAC*a[:,_IDX+1]
        ref = np.maximum(mag.max(1,keepdims=True),.12)
        tone = np.log1p(90*mag/ref)/4.5
        inc = np.maximum(0,np.diff(tone,axis=0,prepend=self.last[None]))
        self.last = tone[-1].copy()
        powers = (mono.reshape(-1,4,BLOCK//4)**2).mean(2)
        db = np.maximum(-80.,10*np.log10(1e-9+powers))
        steps = np.diff(db.ravel(),prepend=self.db).reshape(-1,4)
        self.db = float(db[-1,-1])
        center = db.mean(1)
        brighter = np.log1p(90*a[:,375:850].mean(1)/ref[:,0])
        return np.column_stack((tone,inc,np.clip(steps/12,-2,2),(center+48)/25,brighter)).astype('f')


def features(x):
    return np.concatenate(list(_batches(x)))


def _batches(x):
    ear = Ear()
    count = len(x)//BLOCK*BLOCK
    for i in range(0,count,512*BLOCK):
        yield ear.push(x[i:min(i+512*BLOCK,count)])
