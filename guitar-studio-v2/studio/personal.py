"""Small, local, reversible estimates from human inputs. No generated audio as evidence."""
from __future__ import annotations

from collections import Counter
from functools import cached_property
from dataclasses import dataclass,replace
from statistics import median
import numpy as np


def observe(audio,rate,events,profile,feel,full,locked=False):
    # Every quantity here precedes application of the player's prior.
    gap=np.diff([g.t for g in events])
    good=(gap>.072)&(gap<2.)
    gate=np.array([g.duration for g in events[:-1]])/np.maximum(gap,.001)
    hits=[g.spread for g in events if g.multi and .002<g.spread<.12]
    style=dict(gate=float(np.clip(np.median(gate[good]),.18,1.25)) if good.any() else .95,
               swing=float(feel.swing),spread=float(feel.spread),bpm=60./float(feel.local),
               reliable=float(feel.reliable),chords=sum(g.multi for g in events)/len(events),
               accent=float(np.std([g.gain for g in events]).clip(.03,.60)),
               rake=float(median(hits)) if hits else None)
    p=profile
    reason=''
    if full>=.002:reason='过载'
    elif len(events)<3 or len(audio)<.65*rate or not good.any():reason='有效起音不足'
    elif p.level<.001:reason='输入太轻'
    elif np.median([g.confidence for g in events])<.24:reason='音高证据不足'
    if reason:return dict(reason=reason,style=None,tone=None)
    if locked:reason='本场音色已锁定'
    elif p.selection!='auto':reason='手动音色'
    elif p.voice.count<3:reason='有效音色不足'
    elif max(p.probabilities[:2]+(sum(p.probabilities[2:]),))<.60:reason='琴种不确定'
    tone=None
    if not reason:
        tone=dict(family=p.family,pickup=int(p.pickup),amp=int(p.amp),drive=float(p.drive),
                  inter=p.inter_partial,correction=p.correction,
                  register=float(np.median([max(g.notes) for g in events])),
                  chords=float(style['chords']))
    return dict(style=style,tone=tone,reason=reason)


def compatible(a,b):
    return (a['family']==b['family'] and abs(a['drive']-b['drive'])<.24
            and (a['drive']>.24)==(b['drive']>.24))


def stable(rows):
    # A single mistaken classification cannot bind a new guitar forever.
    if len(rows)<2:return rows
    major=max(rows,key=lambda x:sum(compatible(x,y) for y in rows))
    same=[r for r in rows if compatible(major,r)]
    return same if len(same)>=2 else []


def nested(values):
    return tuple(nested(v) if isinstance(v,list) else v for v in values)


@dataclass(frozen=True)
class Memory:
    styles:tuple=()
    tones:tuple=()
    matching:bool=True

    @cached_property
    def reference(self):
        from . import earmatch
        same=stable(self.tones)
        return dict(**earmatch.fit(same).public(),positions=len(earmatch.fret_map(same)))

    def apply(self,p,row):
        """Blend only comparable observations. Preserve today's dynamics and tuning."""
        t=row['tone']
        if t is None and (row.get('reason') not in ('有效起音不足','有效音色不足','琴种不确定')
                          or p.selection!='auto'):return p
        known=stable(self.tones)
        current=t or dict(family=p.family,drive=p.drive)
        if len(known)>=2 and not compatible(current,known[0]):
            row.update(tone=None,reason='琴种或增益变化，请检查分组')
            return p
        if not self.matching:return p
        related=[r for r in known if compatible(current,r)]
        if not related:return p
        if any(r.get('mirror') for r in related):
            from . import earmatch
            fit=earmatch.fit(related)
            if not fit.ready:return p
            row['nearby']=fit.rounds
            identity=p.identity
            if p.family=='electric' and p.drive<.41:
                identity=earmatch.enrich(identity,related)
            return replace(p,learned=fit,identity=identity)
        if t is None:return p
        # Avoid mistaking a new register, or a transition to chords, for a new pickup.
        close=[r for r in related if abs(r['register']-t['register'])<=9
               and abs(r['chords']-t['chords'])<.52]
        weight=.75*len(close)/(len(close)+2.)
        def blend(name,value,limit):
            if not value or not close:return value
            x=np.asarray(value)
            examples=[r[name] for r in close if np.shape(r[name])==x.shape]
            if not examples:return value
            delta=np.median(examples,axis=0)-x
            return nested((x+weight*np.clip(delta,-limit,limit)).tolist())
        pickup,amp=p.pickup,p.amp
        # The cabinet is performance-specific. Do not force a different amp
        # merely because the player favours a pickup at a different gain.
        votes=Counter((r['pickup'],r['amp']) for r in related if r['amp']==p.amp)
        if not votes:votes[(p.pickup,p.amp)]=0
        (best,count),=votes.most_common(1)
        if count>=2 and count/max(1,sum(votes.values()))>=.55 and p.drive<.22 and p.family=='electric':
            pickup,amp=best
        correction=p.correction
        matched=[r['correction'] for r in related if (r['pickup'],r['amp'])==(pickup,amp) and r['correction']]
        if (pickup,amp)!=(p.pickup,p.amp):
            correction=tuple(np.median(matched,axis=0).tolist()) if matched else ()
        elif len(matched)>=2 and correction:
            # Only learn the residual after accounting for pitch and the current
            # simulated string. Averaging entire spectra also averages melodies.
            center=np.median(matched,axis=0)
            w=.75*len(matched)/(len(matched)+2)
            correction=tuple((np.asarray(correction)+w*np.clip(center-correction,-6.,6.)).tolist())
        row['nearby']=len(close)
        return replace(p,inter_partial=blend('inter',p.inter_partial,4.),
                       pickup=pickup,amp=amp,correction=correction)

    def express(self,plan,events):
        # Adapt touch and articulation, never quantize the current player's onsets.
        if not self.styles:return plan
        chords=sum(g.multi for g in events)/len(events)
        pool=[r for r in self.styles if abs(r['chords']-chords)<.46]
        if not pool:return plan
        w=.38*len(pool)/(len(pool)+3)
        gate=median(r['gate'] for r in pool)
        contrast=median(r['accent'] for r in pool)
        spans=[r['rake'] for r in pool if r['rake']]
        power=float(np.std([g.gain for g in plan.gestures]))
        # Learned contrasts and releases stay bounded even for very short, ambiguous calls.
        accent=w*float(np.clip(contrast/max(.08,power)-1.,-.50,.64))
        stretch=w*float(np.clip(gate-plan.intent.feel.gate,-.36,.25))
        seq=[]
        for i,g in enumerate(plan.gestures):
            release=1.
            if (i+1<len(plan.gestures) and g.articulation in ('pick','finger','double','chord','strum')
                and not g.pitch_paths and not g.linked and not g.fret_lift):
                release=1.+stretch
                if release>1.:
                    gap=plan.gestures[i+1].t-g.t
                    release=min(release,max(1.,.97*gap/max(.01,g.duration,*g.string_hold)))
            rake=1.
            if spans and g.spread>.003 and g.articulation=='strum':
                rake=1.+w*np.clip(median(spans)/g.spread-1.,-.32,.32)
            seq.append(replace(g,gain=float(np.clip(g.gain+accent*(g.gain-1.),.08,2.4)),
                         duration=g.duration*release,string_hold=tuple(h*release for h in g.string_hold),
                         spread=float(g.spread*rake),offsets=tuple(float(t*rake) for t in g.offsets)))
        return replace(plan,gestures=seq,search={**plan.search,'personal_touch':dict(
            phrases=len(pool),accent=round(accent,4),release=round(stretch,4))})

    def describe(self):
        styles=self.styles
        tones=stable(self.tones)
        steady=[s for s in styles if s['reliable']>.55]
        return dict(phrases=len(styles),matched=len(tones),comparison=self.reference,
                    family=tones[0]['family'] if tones else '',
                    bpm=round(median(s['bpm'] for s in steady)) if steady else None,
                    gate=round(100*median(s['gate'] for s in styles)) if styles else None,
                    accent=round(100*median(s['accent'] for s in styles)) if styles else None)
