"""Harmonic evidence, playable grips, and independent pitch trajectories.

Salience is computed from parabolically refined spectral maxima. A chord
classifier can guide weak notes, but it cannot create a chord in a periodic
single string. Double stops stay double stops.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import itertools

import numpy as np
from scipy import fft, ndimage

from .features import SR
from .strings import TUNING, shapes, pick_string

NOTES = np.arange(40,89)
F0 = 440 * 2.**((NOTES-69)/12)


def midi(f):
    return 69 + 12*np.log2(np.maximum(f,1e-6)/440.)


def frequency(n):
    return 440 * 2.**((n-69)/12)


@lru_cache(1)
def masks():
    library = shapes()
    mask = np.zeros((len(library), len(NOTES)), 'f')
    chroma = np.zeros((len(library),12),'f')
    for row,pc,grip in zip(mask,chroma,library):
        row[np.array(grip.notes)-40] = 1
        pc[np.array(grip.notes)%12] = 1
    count = mask.sum(1)
    nclass = chroma.sum(1)
    bass = np.argmax(mask,1)
    return library, mask, chroma, count, nclass, bass


def peaks(x):
    if len(x)<185:
        return np.empty(0), np.empty(0)
    size = min(16384,max(4096,1<<(3*len(x)-1).bit_length()))
    a = abs(fft.rfft((x-x.mean())*np.hanning(len(x)),size))
    ids = np.flatnonzero((a[1:-1]>a[:-2]) & (a[1:-1]>=a[2:]))+1
    ids = ids[(ids>73*size/SR)&(ids<3300*size/SR)]
    if not len(ids):
        return np.empty(0),np.empty(0)
    ids = ids[a[ids]>.032*a[ids].max()]
    if not len(ids):
        return np.empty(0),np.empty(0)
    left,mid,right = a[ids-1],a[ids],a[ids+1]
    hz = (ids+.5*(right-left)/np.maximum(1.e-15,2*mid-left-right)) * (SR/size)
    return hz, (mid/mid.max())**.78


def _two(pitches, previous):
    a,b = sorted(pitches)
    options = []
    for i,j in itertools.combinations(range(6),2):
        u,v = a-TUNING[i], b-TUNING[j]
        if min(u,v)<0 or max(u,v)>24 or (min(u,v)>0 and abs(v-u)>5):
            continue
        options.append((abs(v-u)*.56+.18*max(u,v)+.32*(j-i)+
                        (.3*abs(i-previous[0]) if previous else 0), ((i,a),(j,b))))
    return min(options)[1] if options else None


@dataclass
class Reading:
    strings: tuple
    root: int = -1
    quality: str = ''
    support: float = 0.
    monophonic: float = 0.


def identify(x, prior, previous=None, texture=None):
    """Initial pitches from clean post-attack samples, at 12 kHz."""
    freq, level = peaks(x)
    if len(freq)==0 or len(freq)>118:
        return None
    ratio = freq / F0[:,None]
    h = np.rint(ratio)
    error = abs(freq - h*F0[:,None])
    tolerance = np.maximum(2.9, freq*.0155)
    fit = np.exp(-.5*(error/tolerance)**2) * level
    evidence = np.array([(fit*(h==k)).max(1) for k in range(1,7)])
    fundamental = evidence[0]
    explained = ((error<np.maximum(3.6, freq*.025)) * (h>=1) * level**2).sum(1) / (level@level)
    mono = (explained*(.17+evidence[0]+.5*evidence[1]+.28*evidence[2]))
    monoid = int(mono.argmax())
    mononote = int(NOTES[monoid])
    single = Reading(((pick_string(mononote,previous),mononote),),support=mono[monoid],monophonic=explained[monoid])
    guided = texture is not None and texture[0][2:].sum()>.69 and prior[1]>.60
    firm = np.sort(prior[3:])[-3]>.76 and prior[1]>.92
    if not (guided or firm) and explained[monoid]>.961 and fundamental[monoid]+evidence[1,monoid]>.18:
        return single
    s = np.array([1.,.53,.33,.18,.12,.08]) @ evidence
    s *= np.minimum(1.,(fundamental+.045*evidence[1]+.055*evidence[2])/.235)
    for step, strength in ((12,.65),(19,.73),(24,.77),(28,.77)):
        s[step:] *= 1.-strength*np.minimum(1.,s[:-step]/.60)
    if s.sum()<.20:
        return None
    strong = np.argsort(-s)
    lead = int(strong[0])
    second = int(strong[1])
    # Unexplained spectral power matters even when one note is far louder.
    order = strong[:2]
    two_fit = np.any((error[order]<np.maximum(3.6,freq*.025)) & (h[order]>=1),axis=0)
    power = float((two_fit*(level**2)).sum()/(level@level))
    multi = float(prior[1])
    if multi < .5 and (explained[monoid]>.80 or s[second]<.13*s[lead]):
        return single
    if not (firm or guided) and (power>.92 and s[second]>.13*s[lead] and s[strong[2]]<.53*s[second]
            and explained[monoid]<.86 and abs(lead-second)>=2):
        pair = _two(tuple(int(n)+40 for n in order),previous)
        if pair:
            return Reading(pair,support=power,monophonic=single.monophonic)
    if multi < .29 and (explained[monoid]>.51 or s[second]<.30*s[lead]):
        return single
    library, mask, chroma, count, nclass, bass = masks()
    score = (mask @ s.astype('f')) / (count**.417)
    score *= np.where(nclass==4,.956,np.where(nclass==2,.86,1.))
    score *= np.where(fundamental[bass]<.047,.902,1.)
    probability = np.asarray(prior[3:],'f')
    prob_score = (chroma @ probability) / (nclass**.66)
    conf = float(np.clip((multi-.3)/.5,0.,1.))
    score *= 1. + conf * prob_score * (.32 if len(x)>1600 else .45)
    if texture is not None:
        size_prob, note_prob = texture
        extra = (mask @ note_prob) / count
        score *= (1. + .42 * extra)
        score *= np.where(count>=4, 1. + .30*size_prob[3], 1. + .12*size_prob[2])
        if firm:
            top = np.argsort(-probability)[:3]
            bonus = np.where((chroma[:,top].sum(1)==3) & (nclass==3),1.,0.)
            score *= 1. + .24*bonus
    best = int(score.argmax())
    choice = library[best]
    support = s[mask[best]>0]
    if not (firm or guided) and ((support > .085*support.max()).sum()<3 or support.sum()<.30*s.sum()):
        if multi<.52 or single.monophonic>.68:
            return single
        if s[second]>.17*s[lead]:
            pair = _two(tuple(int(n)+40 for n in order),previous)
            if pair:
                return Reading(pair,support=power,monophonic=single.monophonic)
        return None
    return Reading(choice.strings, choice.root, choice.quality,
                   float(support.sum() / s.sum()),single.monophonic)


def contours(x, strings, *, step=180):
    """Follow actual frequency peaks rather than quantizing to the nearest fret.

    Track strongest partials close to the previous pitch, downweight partials
    explained by another active string. Return relative semitones in time order.
    """
    if len(x)<int(.105*SR):
        return ()
    k = 864 if min(n for s,n in strings)<53 else 624
    size = 4096
    idx = np.arange(k//2, len(x)-k//2+1, step)
    if not len(idx):
        return ()
    windows = np.lib.stride_tricks.sliding_window_view(x,k)[::step]
    mag = np.abs(fft.rfft(windows*np.hanning(k).astype('f'), size, axis=1))[:,:1250]
    pos = np.nonzero((mag[:,1:-1]>mag[:,:-2])&(mag[:,1:-1]>=mag[:,2:])&
                     (mag[:,1:-1]>.037*mag.max(1,keepdims=True)))
    frame, bins = pos[0],pos[1]+1
    a,b,c = mag[frame,bins-1],mag[frame,bins],mag[frame,bins+1]
    hz = (bins+.5*(c-a)/np.maximum(1e-13,2*b-c-a)) * (SR/size)
    limits = np.searchsorted(frame,np.arange(len(windows)+1))
    origin = np.array([n for s,n in strings],float)
    previous = origin.copy()
    last_speed = np.zeros_like(origin)
    path = np.zeros((len(windows),len(strings)))
    energy = mag.max(1)
    for t,(lo,hi) in enumerate(zip(limits,limits[1:])):
        if lo==hi or energy[t]<max(1.e-6,energy.max()*.034):
            path[t] = previous
            continue
        freq = hz[lo:hi]
        strength = b[lo:hi]/energy[t]
        forecast = previous + .48*last_speed
        f = frequency(forecast)[:,None]
        harm = np.rint(freq/f).clip(1,8)
        matches = midi(freq[None,:]/harm)
        err = matches-forecast[:,None]
        allowed = .34 + np.minimum(.34,42./f)
        support = (strength[None,:]**.88)/(harm**.69)
        support *= np.exp(-.5*(err/allowed)**2) * (abs(err)<1.13)
        if len(strings)>1:
            high = support.max(0,keepdims=True)
            support *= np.where(support<.67*high,.04,1.)
        weights = support.sum(1)
        center = (matches*support).sum(1)/np.maximum(weights,1e-8)
        center = np.where(weights>.06,center,previous)
        center = np.clip(center,previous-.83,previous+.83)
        last_speed = center-previous
        previous = center
        path[t] = previous
    t0 = (idx / SR).round(4)
    path = ndimage.median_filter(path, size=(3,1),mode='nearest')-origin
    return tuple((s, tuple(zip(t0.tolist(),path[:,i].round(4).tolist()))) for i,(s,n) in enumerate(strings))
