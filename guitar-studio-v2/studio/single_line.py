"""Conservative check of a single unexpected chord inside a picked line."""
from dataclasses import replace
import numpy as np
from scipy import fft
from .features import mono,change_rate,SR
from .strings import pick_string


def single_peak(y):
    """Require a single stable, high fundamental over multiple full windows.

    A short pick can precede the rest of a sweep. Inspect the whole
    attack region and refuse to remove a chord on one clear frame.
    """
    n=round(.072*SR)
    if len(y)<n+round(.032*SR):return None
    windows=np.lib.stride_tricks.sliding_window_view(y,n)[::round(.016*SR)]
    power=abs(fft.rfft(windows*np.hanning(n).astype('f'),4096,axis=1))**2
    hz=fft.rfftfreq(4096,1./SR)
    power[:,hz<55.]=0.
    level=power.sum(1)
    active=level>max(1.e-8,.025*float(level.max()))
    if active.sum()<3:return None
    power=power[active]
    center=hz[np.argmax(power,axis=1)]
    if center.min()<315. or center.max()>1330.:return None
    pitch=69.+12.*np.log2(center/440.)
    note=int(np.rint(np.median(pitch)))
    if np.max(abs(pitch-note))>.45:return None
    share=(power*(abs(hz[None,:]-center[:,None])<30.)).sum(1)/level[active]
    if np.min(share)<.89 or np.median(share)<.94:return None
    return note


def resolve(audio,sr,notes):
    """Keep timing, pressure and repeated attacks. Never erase a real rest."""
    if len(notes)<3 or sum(g.multi for g in notes)>.34*len(notes):return notes,[]
    changes=[]
    updated=list(notes)
    for i,g in enumerate(notes):
        if (not g.multi or g.articulation not in ('strum','double')
                or g.pitch_paths or g.contacts or g.duration<.104):continue
        nearby=notes[max(0,i-2):i]+notes[i+1:i+3]
        if any(h.multi for h in nearby):continue
        stop=notes[i+1].t if i+1<len(notes) else len(audio)/sr
        end=min(stop,g.t+g.duration,g.t+.206)
        if end-g.t<.104:continue
        x=mono(audio[round(g.t*sr):round(end*sr)])
        heard=single_peak(change_rate(x,sr,SR))
        if heard is None:continue
        # An octave partial can dominate a chord. Only resolve a pitch
        # corroborated by a neighbouring melody note, outside this grip.
        if heard in g.notes or not any(h.notes==(heard,) and abs(h.t-g.t)<.55 for h in nearby):continue
        if any((heard-p)%12==0 for p in g.notes):continue
        prior=notes[i-1].strings[-1] if i else None
        string=pick_string(heard,prior)
        updated[i]=replace(g,strings=((string,heard),),articulation='pick',root=-1,quality='',
                           up=None,spread=0.,direction_confidence=0.,technique_confidence=0.,
                           dynamics=(),offsets=(),string_hold=(),color_paths=(),fret_lift=())
        changes.append(dict(time=round(float(g.t),4),estimated=g.notes,heard=heard))
    return (updated if changes else notes),changes
