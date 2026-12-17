"""Fretted, dynamic single-string sources. No waveform from a player is replayed."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import io,json,threading,zipfile
import numpy as np
import soundfile as sf
from .strings import TUNING

ROOT=Path(__file__).resolve().parents[1]
SR=48000
FAMILIES=('steel','nylon','electric')
class Instrument:
    def __init__(self,name):
        if name not in (*FAMILIES,'articulations','touch','touch_bridge','contact','soundboard'):raise ValueError(name)
        self.name=name
        dst=ROOT/'instruments'/(name+'.guitar')
        if not dst.is_file():raise ValueError('缺少逐弦音源。请先完整解压吉他工作室。')
        self.lib=zipfile.ZipFile(dst)
        original=json.loads(self.lib.read('index.json'))
        self.info={tuple(map(int,k.split('-'))):row for k,row in original.items()
                   if abs(row['cents'])<45 and row['rms']>=.025}
        self.lock=threading.RLock()

    @lru_cache(460)
    def closest(self,s,p,layer):
        """Preserve exact pitch and layer in the reachable positions.
        If one DI is defective, first use another pickup on the same fret.
        """
        if (s,p,layer) in self.info:return (s,p,layer)
        return min(self.info,key=lambda u:40*abs(p-u[1])+5*abs(s-u[0])+abs(layer-u[2]))
    @lru_cache(208)
    def read(self,key):
        name='-'.join(map(str,key))
        with self.lock:data=self.lib.read(name+'.flac')
        audio,sr=sf.read(io.BytesIO(data),dtype='float32')
        if sr!=SR or audio.ndim!=1 or not np.isfinite(audio).all():raise ValueError('单弦音源校验失败。')
        audio/=self.info[key]['rms']
        audio.flags.writeable=False
        return audio

@lru_cache(8)
def bank(name):
    return Instrument(name)
