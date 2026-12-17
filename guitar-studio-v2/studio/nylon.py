"""Right-hand contact on a nylon-string guitar.

The library labels a finger and two plectrum types, not three pressures
of the same finger. A louder rest stroke is still a finger stroke. Keep
effort in the performed dynamics and excitation, independent of the tool.
"""
from functools import lru_cache
import numpy as np
from scipy import signal
from .instrument import SR

def finger(shot):
    return shot.direction is None and shot.technique not in ('strum','rake','palm-mute','dead')

@lru_cache(188)
def source(lib,s,p):
    k=(s,p,0)
    if k in lib.info and 'Finger' in lib.info[k]['source']:return k
    # At very high positions a neighbouring recorded fret may be closer
    # than crossing to another string. Preserve the intended pitch.
    return min((u for u in lib.info if 'Finger' in lib.info[u]['source']),
               key=lambda u:9*abs(u[1]-p)+4*abs(u[0]-s))

@lru_cache(128)
def cut(pitch):
    f=440.*2**((pitch-69)/12.)
    return signal.butter(3,min(402.,.67*f),btype='highpass',fs=SR,output='sos')

@lru_cache(96)
def free_string(lib,key):
    from . import repair
    x=repair.read(lib,key)
    if key[1]<52:return x
    # The soft recording contains a body knock around 96/188 Hz. On
    # high frets it can be louder than the played note. Do not re-excite
    # the resonator separately for every voice of one pinched chord.
    clean=signal.sosfilt(cut(key[1]),x).astype('f')
    n=min(round(.185*SR),len(x))
    power=lambda a:np.sqrt(np.mean(a[:n]**2)+1.e-10)
    keep=.07 if key[1]<75 else .019
    clean+=(x-clean)*np.float32(keep)
    amp=min(4.25,float(power(x)/power(clean)))
    clean*=np.float32(amp)
    clean.flags.writeable=False
    return clean
