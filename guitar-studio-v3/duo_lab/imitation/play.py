"""Render a fixed tab using the same hands and strings as real-time 06.

Only public note fields can cross the score boundary. No envelope measured
from the reference is used to make the initial rendition.
"""
from __future__ import annotations
from dataclasses import replace
from collections import deque
import numpy as np
from fy.hands import Hands
from fy.instrument import SR,OPEN,Pluck
from fy.ear import BLOCK
from duo_lab.tech.touch import Finger,LINK
from duo_lab.tech.choice import Player,Situation
from .neck import ScoreStrings
from duo_lab.tech.nylon import Chamber
from duo_lab.tech.position import position,Played
from .catalog import Score,Note

class GivenString:
    def arrange(self,n,when,past,lower):
        return n


def basic(score:Score):
    """Use the 06 expression and action priors but retain the tab exactly."""
    hands=Player(7,Hands(7),'natural')
    hands.line.frets=GivenString()
    out=[]
    for e in score.notes:
        m=Pluck(e.time,e.string,e.pitch,.46,e.hold)
        phase=((m.time-score.origin)/score.beat)%1.
        c=Situation(m.time,'lead',score.beat,phase,0,False,False,False,None)
        moves,kind,debug=hands.place([m],c)
        q=moves[0]
        if (q.string!=e.string or q.pitch!=e.pitch or
                q.kind in LINK and (not out or out[-1].string!=e.string or out[-1].pitch!=q.source
                or m.time-out[-1].time>out[-1].hold+.012)):
            q=Finger(m.time,m.string,m.pitch,q.velocity,m.hold)
            hands.link_run=0
        q=replace(q,hold=m.hold,time=m.time)
        hands.last=q
        if hands.line.past:hands.line.past[-1]=q
        out.append(q)
    return out


def assign(t,p,past,used):
    s=position().select(p,t,past) if p<=77 else None
    if s in used or s is None:
        options=[i for i,b in enumerate(OPEN) if 0<=p-b<=20 and i not in used]
        if not options:return None
        s=min(options,key=lambda i:abs(p-OPEN[i]-5))
    return s


def from_heard(events,length,beat=.52,origin=0.):
    past=deque(maxlen=3)
    out=[]
    for t,p,d,*_ in sorted(events,key=lambda z:(z[0],z[1])):
        if t<0 or t>=length or p<40 or p>84:continue
        busy={v.string for v in out[-6:] if t-v.time<.042}
        s=assign(t,p,past,busy)
        if s is None:continue
        out.append(Note(float(t),int(s),int(p),float(np.clip(d,.043,2.4))))
        past.append(Played(t,s,p))
    return Score(length,beat,origin,tuple(out))


def grid(score):
    """A deliberately sparse input. Only pitch and quantized onset survive."""
    quant=score.beat*.25
    strikes=[]
    for n in score.notes:
        mark=max(0.,score.origin+quant*round((n.time-score.origin)/quant))
        if strikes and (mark,n.pitch)==strikes[-1]:continue
        strikes.append((round(mark,7),n.pitch))
    tones=[]
    for i,(t,p) in enumerate(strikes):
        gap=next((q[0]-t for q in strikes[i+1:i+8] if q[0]>t+.02),score.beat)
        tones.append((t,p,min(.83*gap,1.13)))
    return from_heard(tones,score.length,score.beat,score.origin)


def room(dry):
    ir=Chamber()
    dry=np.tanh(.88*dry)
    padded=np.pad(dry,(0,-len(dry)%BLOCK))
    rendered=np.empty_like(padded)
    for k in range(0,len(padded),BLOCK):
        rendered[k:k+BLOCK]=ir.step(padded[k:k+BLOCK])
    return rendered[:len(dry)]


def play(moves,length,engine=None,wet=True):
    a=ScoreStrings() if engine is None else engine
    n=int(round(length*SR))
    y=np.zeros(n,dtype='f')
    for m in moves:
        t=round(m.time*SR)
        if t>=n:break
        if t<a.cursor:raise ValueError('non-monotonic note')
        i=a.cursor
        if t>i:y[i:t]=a.block(t-i)
        a.add(m)
    i=a.cursor
    if i<n:y[i:]=a.block(n-i)
    assert np.isfinite(y).all() and abs(y).max()>1.e-6
    return room(y) if wet else y
