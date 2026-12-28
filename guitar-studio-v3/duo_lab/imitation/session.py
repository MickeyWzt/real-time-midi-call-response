"""Two independent paths. 'read' requires only a score, 'study' a local reference.

The parameter file contains moves and sparse control points, never microphone
audio, complex spectra, phases, or a residual waveform. replay() deliberately
has no audio input. All timing and calibration measurements are offline.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass
import numpy as np
from scipy import signal
from fy.instrument import SR
from .catalog import Score,Note
from .play import basic,play,from_heard
from .listener import ear,pulse
from .controls import inputs,Response,StudyStrings
from .reader import predict
from .partials import analyse,error,K,D,AT,H
from .resonance import ModalStrings
from .meter import compare_full,sound

VERSION=1
PASSES=3

def prepare(raw,rate):
    if not 8000<=rate<=384000:raise ValueError('采样率应在 8–384 kHz 之间。')
    x=np.asarray(raw,dtype='f')
    if x.ndim==2:
        if x.shape[1]>2:raise ValueError('请提供单声道或双声道录音。')
        x=x.mean(axis=1)
    if x.ndim!=1 or len(x)<.5*rate or not np.isfinite(x).all():
        raise ValueError('请使用至少半秒、没有损坏的单人吉他录音。')
    if np.std(x)<1.e-6:raise ValueError('录音接近静音，请检查文件或声道。')
    fac=int(np.gcd(rate,SR))
    ref=signal.resample_poly(x,SR//fac,rate//fac)[:round(len(x)/rate*SR)]
    return x,ref


def transcribe(x,rate):
    events=ear().hear(x,rate)
    if not events:raise ValueError('未找到清晰的吉他单音，请换一段干净的独奏。')
    tab=from_heard(events,len(x)/rate,*pulse(events))
    if not tab.notes:raise ValueError('音符不在吉他音域内。')
    return events,tab


def read(tab):
    """Produce two independent takes with only the same tab as input."""
    if not tab.notes:raise ValueError('谱子中没有音符。')
    moves=basic(tab)
    plain=play(moves,tab.length)
    controls=Response().predict(inputs(moves))
    trained=play(moves,tab.length,StudyStrings(controls))
    return moves,plain,trained


def seed(rows,moves):
    # If an attack is masked by another string, do not transfer its timbre
    # onto two strings. Predict the missing contact from the learned player.
    blind=~np.isfinite(rows[:,0,0])
    if not np.any(blind):return rows.copy()
    out=rows.copy()
    out[blind]=predict(moves)[blind]
    return out


@dataclass
class Result:
    tab:Score
    moves:list
    versions:dict
    metrics:dict
    controls:np.ndarray
    feedback:list
    chosen:int


def study(tab,ref,rounds=PASSES,keep=False):
    if not 1<=rounds<=8:raise ValueError('对照次数应为 1–8。')
    moves,plain,trained=read(tab)
    if abs(len(ref)-SR*tab.length)>1:raise ValueError('乐谱与录音长度不一致。')
    target=sound(ref)
    def check(z):
        values=compare_full(target,sound(z))
        return {k:float(v) if np.isfinite(v) else None for k,v in values.items()}
    versions={'human':ref,'plain':plain,'trained':trained}
    metrics={k:check(v) for k,v in versions.items() if k!='human'}
    rows=analyse(ref,moves)
    live=seed(rows,moves)
    feedback=[]
    best=np.inf
    for j in range(rounds):
        z=play(moves,tab.length,ModalStrings(live))
        stat=check(z)
        if keep:versions[f'pass{j+1}']=z
        cost=stat['spectral']+.64*stat['contour']+.30*stat['complete']
        feedback.append({**stat,'cost':round(cost,5)})
        # Keep a previous pass if it was closer. Never give the target to
        # the renderer, even when selecting among these offline attempts.
        if cost<best:
            best=cost
            versions['coached']=z
            metrics['coached']=stat
            chosen=j+1
            ctrl=live.copy()
        if j+1<rounds:
            gap=error(rows,analyse(z,moves))
            live+=.50*gap
    return Result(tab,moves,versions,metrics,ctrl,feedback,chosen)


def fingerprint(y):
    return hashlib.sha256(np.ascontiguousarray(y,dtype='<f4')).hexdigest()


def freeze(file,r):
    notes=np.array([[m.time,m.string,m.pitch,m.hold] for m in r.tab.notes],dtype='<f8')
    # Preserve high precision so rebuilding is sample-exact on the same host.
    with open(file,'xb') as f:
        np.savez_compressed(f,version=VERSION,notes=notes,seconds=r.tab.length,
             beat=r.tab.beat,origin=r.tab.origin,controls=r.controls,
             checksum=fingerprint(r.versions['coached']))


def replay(file):
    with np.load(file,allow_pickle=False) as z:
        if int(z['version'])!=VERSION:raise ValueError('练习参数版本不兼容。')
        notes=tuple(Note(t,int(s),int(p),d) for t,s,p,d in z['notes'].tolist())
        tab=Score(float(z['seconds']),float(z['beat']),float(z['origin']),notes)
        controls=z['controls']
        digest=z['checksum'].item()
    if not (.49<=tab.length<=601 and .12<tab.beat<2. and np.isfinite(tab.origin)
            and 1<=len(notes)<=40000 and controls.shape==(len(notes),K,D)
            and not np.isinf(controls).any()
            and all(0<=n.time<tab.length and .025<=n.hold<=2.45 for n in notes)):
        raise ValueError('练习参数已损坏。')
    y=play(basic(tab),tab.length,ModalStrings(controls))
    return y,fingerprint(y)==digest
