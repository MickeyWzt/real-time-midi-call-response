"""Phrase-level variation for the optional handoff. Never reads a song."""
from __future__ import annotations
from collections import deque
from dataclasses import replace
import numpy as np
from scipy.special import expit
from fy.music import TRIADS
from duo_lab.solo_form import Solo
from .phrasing import groove,line_context

class FreeSolo(Solo):
    def __init__(self,*args,**kwargs):
        self.time_model=groove()
        self.occupied=deque(maxlen=18)
        self.drag=0.
        self.pressure=0.
        super().__init__(*args,**kwargs)

    def begin(self):
        super().begin()
        i=self.bar%8
        if i==2 and self.part!=2:
            cells=self.asked
        else:
            cells=self.time_model.cycle(self.bar,self.part,self.occupied,self.grid,self.rng)
        if i==0:self.asked=cells
        self.cells=cells
        self.occupied.extend(16*self.bar+k for k in cells)
        # The phrase leans, then breathes, without walking away from the beat.
        self.beat=self.grid*(1.+(.031 if i==7 else .016 if i==3 else -.009 if i in (1,2,4,5) else -.006))
        if i==0:self.answer=[]

    def pitch(self,slot,cadence):
        pool=self.pool
        triad=TRIADS[self.chord]
        harmonic=np.zeros(12)
        harmonic[triad]=1.
        gap=self.when-self.last
        pred,shape=self.motion.predict(harmonic,self.known,self.line,gap)
        last=self.line[-1] if self.line else 65
        prev=self.line[-2] if len(self.line)>1 else last
        before=self.line[-3] if len(self.line)>2 else prev
        x=line_context(slot,gap,last-prev,prev-before,last-65)
        repeat=float(expit(self.time_model.predict('repeat',x)))
        turn=float(expit(self.time_model.predict('turn',x)))
        delta=pool-last
        interval=self.hands.intervals[1+int(np.sign(last-prev)),int(gap>.35)]
        score=.43*pred[np.clip(delta+12,0,24)]+.22*np.log(.001+interval[np.clip(delta+8,0,16)])
        is_chord=np.isin(pool%12,triad)
        strong=slot in (0,8)
        end=self.index==len(self.cells)-1
        score+=(2.1 if strong else 1.28 if end else .46)*is_chord
        register=(64,66,69,64)[self.part]+(1.5 if self.bar%8 in (2,5) else 0.)
        score-=.104*np.abs(pool-register)+.135*np.maximum(0,np.abs(delta)-4)+1.8*(abs(delta)>8)
        if slot==0:score-=7*(~is_chord)
        # A voice can stay on a note. Let its measured repetition probability,
        # rather than a permanent same-pitch penalty, govern small echoes.
        if not self.line or last==prev or (strong and last%12 not in triad):
            repeat=0.
        if self.index:
            desire=self.motif[(self.index-1)%len(self.motif)]
            if self.bar%4 in (1,3):desire=-desire
            score+=.45*(np.sign(delta)==np.sign(desire))-.079*abs(delta-desire)
            if self.bar%8==2 and self.index in self.call:
                score+=1.78*(delta==self.call[self.index])
        if prev!=last:
            score+=(.51+2.1*(turn-.5))*((last-prev)*delta<0)
        if len(self.line)>=4 and prev==self.line[-4] and last==before:
            score-=2.8*(pool==prev)
        if cadence:
            score+=8.*(pool%12==triad[0])
            score-=.25*abs(pool-65)
        if not cadence and self.rng.random()<min(.35,.89*repeat):
            pick=last
        else:
            if self.line:score-=2.8*(delta==0)
            pick=int(pool[np.argmax(score+self.rng.gumbel(size=len(pool))*.53)])
        if self.bar%8==0:self.call[self.index]=pick-last
        self.line=(self.line+[pick])[-12:]
        return pick,shape

    def note(self):
        at=self.when
        gap=at-self.last
        ending=self.index==len(self.cells)-1
        slot=self.cells[self.index]
        beat=self.beat
        prior=self.line[-1] if self.line else None
        notes,info=super().note()
        span=self.when-at
        step=info['top']-prior if prior is not None else 0
        lag,ratio,db=self.time_model.touch(slot,gap,span,beat,step,self.rng)
        # The scatter of the human performances is useful, predicting the
        # exact number of milliseconds per note wasn't reliable. Allow an
        # articulated pickup without moving the next barline.
        self.drag=.34*self.drag+.66*lag
        if not ending:
            self.when+=float(np.clip(self.drag,-.018,.018))
            self.when=max(at+.099,self.when)
        span=self.when-at
        self.gaps[-1]=span
        self.pressure=.54*self.pressure+.46*db
        amount=10**(float(np.clip(.34*db+.25*self.pressure,-2.45,2.35))/20.)
        out=[]
        for n in notes:
            if n.pitch==info['top']:
                gate=np.clip(.78*ratio+.22*n.hold/span,.48,1.045)
                if ending and not info['cadence']:gate*=.83
                if info['cadence']:gate=.878
                hold=float(np.clip(span*gate,.077,1.80))
                v=float(np.clip(n.velocity*amount,.153,.728))
                n=replace(n,hold=hold,velocity=v,bend=())
            out.append(n)
        info.update(gate=round(float(hold/span),4),span=round(span,5))
        return out,info
