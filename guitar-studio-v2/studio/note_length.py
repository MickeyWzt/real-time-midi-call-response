"""Conditional release fraction for guitar gestures, including rests."""
from functools import lru_cache
import numpy as np
from .instrument import ROOT

MODEL = ROOT/'models/phrase_gate_1.npz'
SHAPE = ROOT/'models/phrase_gate_spread_1.npz'
QUANTILES = np.linspace(.05,.95,10)


def design(past, future, beat):
    # Seconds since the start, duration and polyphony. No future durations.
    t, duration, width = np.asarray(past,dtype=float).T
    out, voices = np.asarray(future,dtype=float).T
    gaps = np.maximum(.04,np.diff(t))
    gates = np.clip(duration[:-1]/gaps,.065,1.)
    lengths = np.minimum(1.65,duration[:-1])
    intervals = np.maximum(.04,np.diff(out))
    log = np.log(intervals)
    distance = log[:,None]-np.log(gaps)
    chord = voices[:-1]>1
    nearby = np.exp(-.5*(distance/.43)**2)
    nearby *= np.where(chord[:,None]==(width[:-1]>1),1.,.43)
    nearby *= np.linspace(.64,1.,len(gaps))
    expected = (nearby@gates+gates.mean())/(1.+nearby.sum(1))
    absolute = (nearby@lengths+np.median(lengths))/(1.+nearby.sum(1))
    local = np.clip(absolute/intervals,.06,1.)
    density = np.clip(intervals/np.median(gaps),.15,4.)
    metric = intervals/beat
    z = np.stack([log, np.minimum(intervals,1.8), np.log(density), np.clip(metric,0.,4.),
                  np.cos(2*np.pi*metric),np.cos(4*np.pi*metric),
                  np.r_[0.,np.diff(log)],np.r_[np.diff(log),0.],
                  chord.astype(float),np.minimum(voices[:-1],5)/5.,
                  expected,local,local*chord,expected*chord,expected*log,
                  np.maximum(log+.9,0.),np.maximum(log+.35,0.)],1)
    summary = [gates.mean(),np.median(gates),np.std(gates),np.mean(gates<.54),
               np.mean(width>1),np.median(lengths),np.std(np.log(gaps))]
    return np.column_stack([z,np.broadcast_to(summary,(len(z),len(summary)))])


@lru_cache(1)
def load():
    if not MODEL.is_file():return None
    with np.load(MODEL,allow_pickle=False) as d:return dict(d)


def predict(x,params):
    return np.clip((x-params['mean'])/params['scale']@params['w']+params['bias'],.16,.99)


def forecast(events, notes, starts, beat):
    params=load()
    if params is None:return None
    x=design([(g.t,g.duration,len(g.strings)) for g in events[-32:]],
             [(t,len(g.strings)) for g,t in zip(notes,starts)],beat)
    return predict(x,params)


def measure(events):
    t,d,width=np.asarray(events,dtype=float).T
    dt=np.maximum(.03,np.diff(t))
    ratio=np.clip(d[:-1]/dt,.065,1.)
    return np.r_[np.quantile(ratio,QUANTILES),np.quantile(np.log(dt),[.15,.5,.85]),
                 ratio.mean(),ratio.std(),np.mean(ratio>.94),np.mean(width>1),
                 np.mean(width>=3),np.std(np.log(dt)),np.median(d[:-1])]


@lru_cache(1)
def transfer_weights():
    if not SHAPE.is_file():return None
    with np.load(SHAPE,allow_pickle=False) as d:return dict(d)


def calibrate(x,params):
    z=np.clip((x-params['mean'])/params['scale'],-3.,3.)
    return np.sort(np.clip(z@params['w']+params['bias'],.1,1.),axis=-1)


def redistribute(events,notes,original,expected):
    """Preserve duration contrast. The predictor ranks releases, not absolute lengths."""
    reg=transfer_weights()
    if reg is None or len(notes)<6 or len(events)<7:return expected
    evidence=measure([(g.t,g.duration,len(g.strings)) for g in events[-32:]])
    quantiles=calibrate(evidence,reg)
    # Don't infer a broad spread of releases from repeated, even strokes.
    if evidence[14]<.063:
        quantiles=.74*evidence[:10]+.26*quantiles
    ratio=np.clip(np.array([g.duration for g in notes[:-1]])/np.diff(original),.07,1.)
    priority=.65*ratio+.35*expected
    # A tie gets one rank. Position in the answer is not a reason to make a
    # repeated chord gradually longer or shorter.
    distance=priority[:,None]-priority
    rank=((distance>.026).sum(1)+.5*(abs(distance)<=.026).sum(1))/len(priority)
    transferred=np.interp(rank,QUANTILES,quantiles)
    return .85*transferred+.15*expected
