"""Release a picked string without changing the arrangement or its attack.

The calibration targets are losses relative to the body of the note just
before finger lift. They include the recorded string's own decay. Only the
missing loss should be applied to a new recording of that string.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import json
import numpy as np
from .instrument import ROOT, SR
from .grips import possible
from .strings import TUNING

MUTED = ('dead', 'palm-mute')
LINKED = ('slide', 'hammer', 'pull-off')


@lru_cache(1)
def curves():
    fit = json.loads((ROOT / 'models/ringout.json').read_bytes())
    times = np.asarray(fit['times'], 'f')
    return (times, {k: np.maximum.accumulate(v['db']) for k, v in fit['curves'].items()},
            fit['body'])


@dataclass(frozen=True)
class Release:
    kind: str
    length: int                 # samples from this pick, never past the next contact
    fade: int


def schedule(score, strikes):
    """Decide on the complete score, including when rendering a live prefix."""
    notes = score.gestures
    taps = {tap.after for tap in score.ghosts}
    return [decide(h, notes, taps) for h in strikes]


def capacity(length, strikes, plans):
    # Leave space for the body and the final master fade after finger lift.
    for h, plan in zip(strikes, plans):
        if plan is not None:
            length = max(length, h.sample + plan.length + round(.155 * SR))
    return length


def decide(h, notes, taps):
    g = notes[h.index]
    if (h.technique in MUTED or g.contacts or g.fret_lift or h.index in taps
            or h.hold < .062 * SR):
        return None
    # Each string has a different picked time within a sweep. A grip-level
    # timestamp here would close the later strings before the pick arrives.
    contact = h.next_contact
    if h.index == len(notes)-1:
        if h.hold < .175 * SR or g.duration < .20:
            return None
        return Release('ending', h.hold + round(1.06 * SR), round(.085 * SR))

    next_g = notes[h.index+1]
    if next_g.articulation in MUTED:
        return None
    same_string = dict(next_g.strings).get(h.s)
    if contact and contact - h.hold <= .016 * SR:
        return Release('repluck', contact, round(.0055 * SR))
    if same_string is not None and next_g.articulation in LINKED and contact:
        if contact - h.hold < .06 * SR:
            return Release('slur', contact, round(.007 * SR))
        return None

    end = (h.sample + h.hold) / SR
    interval = next_g.t - g.t
    gap = next_g.t - end
    # Detached gestures and written rests are intentional. Do not heal them.
    if gap > .245 or (gap > .07 and g.duration < .33 * interval):
        return None
    # A finger that can stay down on a common pitch can ring up to the next
    # touch. A different fretting on this string cannot overlap that touch.
    common = same_string == h.p
    open_bass = h.p == TUNING[h.s] and h.s < 3
    if same_string is None and not (g.multi or next_g.multi):
        if min(abs(p-h.p) for p in next_g.notes) <= (4 if open_bass else 2):
            return None
    until = h.hold + round(.34 * SR)
    if contact:
        until = min(until, contact)
    # Never add a ringing voice over an incompatible grip or a later muted
    # stroke. The original hold and the player's release decision take priority.
    for j in range(h.index+1, len(notes)):
        n = notes[j]
        when = round(n.t * SR) - h.sample
        if when >= until:
            break
        if h.s in dict(n.strings):
            if n.articulation in MUTED:
                until = min(until, when)
            break
        if (n.articulation in MUTED or j in taps or not possible((*n.strings, (h.s, h.p)))
                or min(abs(p-h.p) for p in n.notes) <= 1):
            until = min(until, when)
            break
    if until <= h.hold:
        return None
    if until - h.hold <= .018 * SR:
        return Release('repluck', until, round(.006 * SR))
    kind = 'chord' if g.multi else 'single'
    fade = .009 if common and until == contact else .018 if until == contact else .043
    return Release(kind, until, round(fade * SR))


def apply(y, h, plan):
    """Attenuation only. Do not synthesize sound in silence or loop samples."""
    n = len(y)
    if not n:
        return
    stop = h.hold
    if plan.kind not in ('repluck', 'slur') and n > stop:
        times, targets, body = curves()
        # Estimate the *recording's* loss over the same windows as the fit.
        # Use a few integrated powers, never a rectified sample follower.
        start = max(0, stop - round(.075 * SR))
        power = np.empty(n-start+1, 'd')
        power[0] = 0.
        np.cumsum(np.square(y[start:]), dtype='d', out=power[1:])
        center = stop - start
        ref = max(1, center - round(.015 * SR))
        base = power[ref] / ref
        grid = times[times < (n-stop)/SR+.019]
        if base > 1.e-12 and len(grid):
            a = np.rint((grid-.02)*SR).astype(int) + center
            b = np.minimum(np.rint((grid+.02)*SR).astype(int) + center, n-start)
            mean = (power[b] - power[a]) / np.maximum(1, b-a)
            natural = np.clip(-10*np.log10(np.maximum(mean/base, 1.e-10)), 0., 60.)
            # Do not follow beating partials with a gain pump. Include the
            # already fading pickup, then interpolate a monotone dB envelope.
            loss = np.maximum.accumulate(np.maximum(0., targets[plan.kind][:len(grid)] - natural))
            if plan.kind == 'ending':
                begin, lag = 0., .082
            else:
                # A held sample can be almost as loud at release as at the
                # pick. Recover the missing body loss smoothly before lift.
                # Never add energy to an already weak or stopped string.
                head = np.mean(np.square(y[:min(stop, round(.08*SR))]), dtype='d')
                fall = 10.*np.log10(max(1.e-12, head) / base)
                expected = np.interp(stop/SR, [.132, .245, .475], body[plan.kind])
                extra = float(np.clip(expected-fall, 0., 7.))
                begin, lag = -min(.060, .33*stop/SR), .0
                loss += extra
            first = max(0, stop + round(begin*SR))
            t = (np.arange(first, n, dtype='f') - stop) / SR
            db = np.interp(t, np.r_[begin, grid+lag], np.r_[0., loss])
            # A microphone noise floor is not an infinite sustain target.
            db += np.maximum(0., t - (.29 if plan.kind == 'ending' else .17)) * 40.
            y[first:] *= np.exp(-.11512925465 * db).astype('f')
    # If a recorded pluck itself runs out early, taper what is available.
    fade = min(n, plan.fade if n >= plan.length else round(.031 * SR))
    y[-fade:] *= np.cos(np.linspace(0., np.pi/2, fade, dtype='f'))**2
