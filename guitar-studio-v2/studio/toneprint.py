"""Pitch-aware transfer from a reference take. No samples in the signature."""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import fft, ndimage, signal
from .features import change_rate, mono
from .instrument import ROOT
from .imprint import min_phase

RATE = 24000
N = 1536
HOP = 288
HZ = np.geomspace(78., 10300., 29)
B = len(HZ)
WINDOW = np.hanning(N).astype('f')


@dataclass(frozen=True)
class Signature:
    bands: tuple = ()
    notes: int = 0
    singles: int = 0
    coverage: tuple = ()
    seconds: float = 0.
    mirror: tuple = ()
    standard_open: bool = False


@lru_cache(1)
def filters():
    f = np.maximum(20., fft.rfftfreq(N, 1./RATE))
    w = np.exp(-.5*(np.log2(f[:, None]/HZ)/.18)**2)
    return w.astype('f')


def normalize(energy):
    return 10.*np.log10(np.maximum(1.e-7, energy / max(1.e-12, float(energy.sum()))))


def observe(audio, sr, events):
    """Summarize body, initial pick and the pitch distribution separately."""
    x = change_rate(mono(audio[:int(sr*24)]), sr, RATE)
    notes = [g for g in events if g.t < len(x)/RATE and g.strings]
    if len(x) < N or not notes or np.max(np.abs(x)) < 1.e-6:
        return Signature()
    frames = np.lib.stride_tricks.sliding_window_view(x, N)[::HOP]
    power = np.square(abs(fft.rfft(frames * WINDOW, axis=1))) @ filters()
    full = power.sum(1)
    active = full > max(1.e-9, float(np.percentile(full, 94))*.016)
    if not active.any():
        return Signature()
    t = (np.arange(len(full))*HOP + N//2)/RATE
    onset = np.asarray([g.t for g in notes])
    prior = np.searchsorted(onset, t, side='right')-1
    age = t-onset[prior]
    pick = active & (prior >= 0) & (age < .063)
    body = active & (prior >= 0) & (age >= .063) & (age < .425)
    def summary(mask):
        use = mask if np.count_nonzero(mask) >= 3 else active
        return normalize((power[use] / np.maximum(1.e-8, full[use, None])**.71).mean(0))
    # The same amp will measure much darker on a low riff than on a solo.
    # Estimate the part explained by register and voicing without any sound.
    pitch = np.zeros(128)
    strings = set()
    for g in notes:
        weight = min(.48, max(.04, g.duration))**.6 * np.clip(g.gain, .2, 2.)/len(g.strings)
        for s, p in g.strings:
            if 0 <= p < 128:
                pitch[int(p)] += weight
                strings.add(int(s))
    p = np.flatnonzero(pitch)
    harmonics = np.arange(1, 33)
    freq = 440. * 2.**((p-69)/12.)
    modes = np.log2(freq[:,None,None]*harmonics[None,:,None]/HZ)
    envelope = np.exp(-.5*(modes/.27)**2)
    prior = normalize(np.sum(envelope * (pitch[p,None,None] / harmonics[None,:,None]**1.85), axis=(0,1)))
    bands = np.stack((summary(active), summary(pick), summary(body), prior))
    return Signature(tuple(tuple(map(float, row)) for row in bands), len(notes),
                     sum(not g.multi for g in notes), tuple(sorted(strings)), len(x)/RATE)


def features(reference, performance, family, drive):
    """One local regression per frequency, shared across instruments and keys."""
    r = np.asarray(reference.bands)
    s = np.asarray(performance.bands)
    axis = np.log2(HZ/920.)
    rows = []
    for ix in (0, 1, 2):
        gap = r[ix]-s[ix]
        register = np.clip(r[3]-s[3], -23., 23.)
        smooth = ndimage.gaussian_filter1d(gap, 1.55, mode='nearest')
        local = [gap, smooth, register, gap-register, r[ix], s[ix], r[3], s[3],
                 r[0]-s[0], r[1]-r[2], s[1]-s[2], np.abs(gap),
                 axis, np.full(B, float(ix==1)), np.full(B, drive)]
        for band in (HZ < 315., (HZ >= 315.) & (HZ < 1600.), HZ >= 1600.):
            local.extend((band*gap, band*register, band*smooth, band*1.))
        for strength in (float(family=='electric'), float(family=='nylon'), drive):
            local.extend((strength*gap, strength*register, strength*axis))
        if len(reference.mirror):
            # Reference rendered with the same pitches/playing. The difference
            # is less dependent on what notes the player chose to calibrate.
            m = np.asarray(reference.mirror)
            err = np.clip(r[ix]-m[ix], -16.,16.)
            wide = ndimage.gaussian_filter1d(err,1.55,mode='nearest')
            local.extend((err, wide, r[0]-m[0], m[ix]-s[ix], err*axis))
            for band in (HZ < 315., (HZ >= 315.) & (HZ < 1600.), HZ >= 1600.):
                local.extend((band*err, band*wide))
            for strength in (float(family=='electric'), float(family=='nylon'), drive):
                local.extend((strength*err, strength*wide))
        rows.append(np.column_stack(local))
    return np.stack(rows).astype('f')


MODEL = ROOT/'models/toneprint_1.npz'


@lru_cache(1)
def weights():
    if not MODEL.is_file():
        return None
    with np.load(MODEL, allow_pickle=False) as params:
        return dict(params)


def correction(reference, performance, family, drive, params):
    """Predict a broad residual in dB for each phase, without changing gain."""
    x = features(reference, performance, family, drive)
    z = np.clip((x-params['mean'])/params['sd'], -5., 5.)
    raw = (z @ params['coef'] + params['bias']) * params['amount']
    u = ndimage.gaussian_filter1d(raw, float(params['smooth']), axis=1, mode='nearest')
    bands = np.array(performance.bands[:3])
    w = 10.**(bands/10.)
    u -= (u*w).sum(axis=1, keepdims=True)
    # Below the upper fundamentals a change of chord can dominate the
    # measurement, even when the pickup and microphone are identical.
    trust = np.interp(np.log2(HZ),np.log2([160.,460.,1350.]),[.12,.26,1.])
    u *= trust
    # Do not raise hiss to compensate for missing harmonics.
    boost = np.clip((bands+63.)/14., 0., 1.) * np.where(HZ>6700., 3., 6.)
    u = np.clip(u, -7., boost)
    return u[0]+np.clip(.6*(u-u[0]), -1.75, 1.75)


def apply(y, sr, events, profile):
    ref = profile.reference_tone
    model = weights()
    if not ref.notes or model is None or not len(ref.mirror):
        return y, {'applied': False, 'reason': 'weights' if model is None else 'reference'}
    synth = observe(y, sr, events)
    if not synth.notes:
        return y, {'applied': False, 'reason': 'signal'}
    db = correction(ref, synth, profile.family, profile.drive, model)
    db *= min(1., .4+.15*ref.notes)
    if not np.isfinite(db).all():
        return y, {'applied': False, 'reason': 'nonfinite'}

    def colour(row):
        impulse = min_phase(np.r_[0., HZ, 17000.], np.r_[row[0], row, row[-1]], sr)
        kernel = impulse[:,None] if y.ndim==2 else impulse
        return signal.oaconvolve(y, kernel, axes=0)[:len(y)]

    # Crossfade continuous filters instead of resetting the string at every pick.
    t = np.arange(0., len(y)/sr+.008, .004)
    onsets = np.sort([g.t for g in events if g.strings])
    age = t - onsets[np.maximum(0, np.searchsorted(onsets, t, side='right')-1)]
    pick = np.clip((.122-age)/.081, 0., 1.)
    pick = ndimage.gaussian_filter1d(pick, 2.5)
    w = np.interp(np.arange(len(y))/sr, t, pick).astype('f')
    if y.ndim==2:
        w = w[:,None]
    body = colour(db[2])
    out = body + (colour(db[1])-body)*w
    if ref.standard_open:
        out = preserve_touch(y,out,sr)
    return out, dict(applied=True, version=1, reference_notes=ref.notes,
                     standard_open=ref.standard_open,
                     peak_db=round(float(abs(db).max()), 3))


def preserve_touch(before,after,sr):
    """Keep the player's slow emphasis when an open string is much brighter."""
    hop = round(sr*.035)
    def power(x):
        v = x*x
        if v.ndim==2:
            v = v.mean(1)
        return ndimage.gaussian_filter1d(np.add.reduceat(v,np.arange(0,len(x),hop)),1.6)
    a,b = power(before),power(after)
    floor = max(1.e-10,.001*float(a.max()))
    envelope = np.clip(((a+floor)/(b+floor))**.4,.77,1.30)
    w = np.interp(np.arange(len(before)),(np.arange(len(envelope))+.5)*hop,envelope).astype('f')
    return after*(w[:,None] if after.ndim==2 else w)
