"""Live-only preparation on the input device's sample clock.

A complete harmonic and fingering decision precedes every attack. Rendering
can publish a *prefix* at an articulation boundary while the very same
string states are being extended. The callback never reads a mutable array.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np


def boundary(notes,scale=1.):
    """A short phrase never needs a second mix. On a slower machine
    prefer a longer lead or simply wait for the entire voiced phrase.
    """
    if len(notes)<6:return 0
    end=max(g.t+g.duration for g in notes)
    voices=sum(len(g.strings) for g in notes)
    length=max(1.92,min(5.,(.67+.016*voices+.062*end)*scale))
    if end<length+1.78 or end<length*1.53:return 0
    choices=[]
    for k in range(2,len(notes)-1):
        t=notes[k].t
        if t<length or t>min(end-1.35,length+.91):continue
        cost=t-length-.29*min(.70,t-notes[k-1].t)-.10*(notes[k].gain>1.)
        if notes[k].articulation in ('hammer','pull-off','slide','tremolo'):cost+=.42
        choices.append((cost,k))
    return min(choices)[1] if choices else 0


def first_part(score,k):
    notes=score.gestures[:k]
    end=score.gestures[k].t
    muted=tuple(x for x in score.ghosts if x.after<k and x.at<end)
    return replace(score,gestures=notes,ghosts=muted)


def splice(lead,whole,stop,sr):
    # Both renders have the same string phases and original attacks. Only
    # the long-term spectral statistics and unpitched residuals may differ.
    # Never stretch a note, shift an onset or concatenate two plucks.
    b=min(round((stop-.072)*sr),len(lead)-round(.113*sr),len(whole))
    n=min(round(.28*sr),b//4)
    a=b-n
    if n<round(.046*sr):raise ValueError('无重叠的现场音轨。')
    y=whole.copy()
    y[:a]=lead[:a]
    w=.5-.5*np.cos(np.linspace(0,np.pi,n,dtype='f'))
    w=w.reshape((-1,)+(1,)*(lead.ndim-1))
    y[a:b]=lead[a:b]*(1.-w)+whole[a:b]*w
    return y,a


class Launch:
    """Single producer (synth) and one consumer (session worker)."""
    def __init__(self,clock,start,speed=1.,publish=True,tail=None):
        self.clock=clock
        self.start=start
        self.speed=float(speed)
        self.publish=publish
        self.tail=tail
        self.first=None
        self.sent=False
        self.accepted=False
        self.closed=False
        self.estimate=0.
        self.opening=None
        self.first_ms=None
        self.visible_after=0
        self.seam=0
        self.full=0
        self.sizing=0.
        self.reference=0.
        self.decision=0.
        self.protected=0.

    def now(self):
        return (self.clock.now-self.start)/self.clock.sr

    def prepare(self,cycle,turns,guard,now):
        # Forecast only work that still remains after analysis. The time
        # already spent waiting, including a worker queue, is observable.
        self.reference=max(now,self.now())
        count=sum(p.voice!='brush' for p in cycle.places)*turns
        voices=sum((1. if p.voice in ('high','low') else 2.35+2.95*p.width)
                   for p in cycle.places if p.voice!='brush')*turns
        length=max(1.,turns*cycle.period)
        lead=max(1.92,min(5.,(.67+.016*voices+.062*length)*self.speed))
        partial=self.publish and count>=6 and length>max(lead+1.78,lead*1.53)
        share=min(.88,(lead+.31)/length) if partial else 1.
        self.sizing=.052+.0058*count+(.043+.0083*voices*share+.041*length*share)
        self.estimate=self.sizing*self.speed+.017
        self.decision=max(guard,self.reference+self.estimate)
        if self.tail is not None:
            # A take captured on a ringing string can be more than a
            # second shorter than the sound still entering the device.
            # Reserve room for the release observed *during* analysis.
            heard,release=self.tail()
            edge=heard+release
            if heard>=self.reference-.079:
                edge=max(edge,self.reference+self.estimate+release)
            self.decision=max(self.decision,edge)
        due,index=cycle.entrance(self.decision)
        self.opening=(due,index)
        self.protected=guard
        return due,index

    def stage(self,score):
        if not self.publish or not score.gestures:return 0
        return boundary(score.gestures,self.speed)

    def announce(self,result,stop):
        if self.closed or self.first is not None:return False
        # The first phrase has a genuine release. Only publish it early
        # if the timing budget is sufficient for all remaining gestures.
        left=[g for g in result.plan.gestures if g.t>=stop-.0001]
        seconds=max(g.t+g.duration for g in result.plan.gestures)
        reserve=(.14+.012*sum(len(g.strings) for g in left)+.064*seconds)*self.speed
        overlap=min(stop-.072,len(result.reply)/result.rate-.113)-.28
        if overlap<max(1.,reserve+.24):return False
        self.first_ms=result.milliseconds['total']
        self.first=result
        return True

    def factor(self,now):
        if not self.sizing:return None
        return float(np.clip((now-self.reference)/self.sizing,.54,2.3))

    def available(self):
        return self.first is not None and self.clock.now>=self.visible_after

    def report(self):
        return dict(entry=self.opening[1] if self.opening else None,
                    estimate_ms=round(1000*self.estimate,2),
                    decision_s=round(self.decision,5),
                    speed=round(self.speed,3),published=self.first_ms is not None,
                    streamed=self.sent,joined=self.seam>0,
                    lead_ms=round(self.first_ms,2) if self.first_ms is not None else None,
                    splice_sample=self.seam,rendered_frames=self.full)
