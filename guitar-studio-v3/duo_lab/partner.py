"""Opt-in experimental player. The original Duet remains the reference."""
from collections import deque
import numpy as np
from fy.ear import HZ, BLOCK, SR
from fy.jam import Duet
from fy.music import Decoder,SCALES,WEIGHTS
from .listener import Pulse,Motif

class TrialDuet(Duet):
    def __init__(self,version='full',seed=7,instrument='nylon',brush=False):
        super().__init__(instrument=instrument,seed=seed,brush=brush)
        self.decoder=Partner(seed,brush,version)

    def step(self,x):
        if x.shape!=(BLOCK,) or not np.isfinite(x).all():
            raise ValueError('expected finite mono audio')
        self.decoder.pulse.push(x,(self.frames+1)/HZ)
        before=self.decoder.role
        result=super().step(x)
        if before=='lead' and self.decoder.role=='support':
            # Fade only the unplayed tails of earlier melodic contacts.
            for string,(start,y) in list(self.synth.voices.items()):
                cursor=self.synth.cursor-start
                length=min(round(.105*SR),len(y)-cursor)
                if cursor>0 and length>0:
                    y=y[:cursor+length]
                    y[cursor:]*=np.linspace(1.,0.,length)
                    self.synth.voices[string]=start,y
        return result

class Partner(Decoder):
    def __init__(self,seed=7,brush=False,version='full'):
        super().__init__(seed,brush)
        self.pulse=Pulse()
        self.memory=Motif()
        self.track=deque(maxlen=1400)
        self.history=deque(maxlen=120)
        self.rhythmic=version!='handoff'
        self.recall=version in ('full','memory')
        self.variety=version in ('full','varied')
        self.incoming=False
        self.hints=[]
        self.now=0.

    def advance(self,now,out,role,heard,db,rise):
        self.now=now
        before=self.role
        self.listen(now,heard,role,db,rise)
        if before and self.role is None:
            self.history.clear()
            self.memory=Motif()
            self.incoming=False
            self.hints=[]
        if self.role=='support':
            self.memory.push(now,heard,role,now-self.active<.05)
        if self.role!=before and self.role:
            self.incoming=bool(before)
            self.hints=[]
            if self.recall and before=='support':
                self.memory.prepare(now)
                self.hints=self.memory.hint.copy()
            if self.role=='support':
                self.memory=Motif()
        if self.pulse.locked and round(now*HZ)%5==0:
            self.track.append([round(now-.04,2),round(60/self.pulse.period,1)])
        p,density,poly,duration,energy=out[:5]
        old,prev=self.prev
        self.prev=prev,float(p)
        if (self.first is None or self.role is None or self.chord is None
                or now-self.first<.70 or now-self.active>.27 or now-self.touch>.92):
            return []
        lead=self.role=='lead'
        gap=now-self.last
        age=round(now-self.switch,4)
        changing=self.incoming and self.count==0
        # Stop initiating foreground notes before the old hysteresis has fully settled.
        if lead and (role<.56 or self.belief<.64):return []
        if not lead and (role>.61 or self.belief>.42):return []
        if changing:
            if age<.039 or (gap<(.22 if lead else .32)):return []
            if now-self.active>.12:return []
        elif age<(.09 if lead else .20):return []
        limit=(self.space if lead else .55)-.14*(density-.33)
        if not changing and gap<limit:return []
        if lead and self.phrase>=5 and gap<.64:return []
        if not changing and not lead and gap<.76 and (prev<.48 or self.count%3==0):return []
        floor=(.285 if lead else .34)-.10*min(1.,gap)-.135*(density-.34)
        if self.count==0:floor-=.074
        elif gap>1.45 and now-self.touch<.22 and now-self.active<.08:
            floor=max(.115 if lead else .155,floor-.085*(gap-1.45))
        peak=prev>=floor and old<=prev and p<prev
        # With uncertain pulse, retain the GRU's expressive off-grid response.
        error=self.pulse.error(now+.04) if self.rhythmic and self.pulse.conf>=.64 else None
        if changing:
            if max(role,1-role)<.75:return []
            if error is not None and abs(error)>.022 and age<.29:return []
            if not peak and age<.08:return []
        elif error is not None:
            if abs(error)>.022:return []
            if max(old,prev,p)<floor*.82 and gap<(.76 if lead else 1.08):return []
            if lead and self.phrase>=4 and gap<.70 and max(old,prev,p)<.47:return []
        elif not peak:return []
        hits=self.perform(now,out,gap,prev,db)
        if hits:
            self.log[-1]['pulse']=round(60/self.pulse.period,1) if error is not None else None
            self.log[-1]['handoff']=changing
            self.log[-1]['recall']=bool(lead and self.hints and 2<=self.count<=len(self.hints)+1)
        return hits

    def tune(self,pc,interval,hold):
        last=self.line[-1] if self.line else None
        notes,shape=super().tune(pc,interval,hold)
        pitch=notes[0]
        while self.history and self.now-self.history[0][0]>30:
            self.history.popleft()
        if interval>2.0 or self.count==0:
            self.history.append((self.now,None))
        if last is not None and (self.variety or self.hints):
            candidates=np.arange(57,77)
            key=SCALES[((SCALES@self.colour)+.25*self.colour).argmax()]
            consonant=WEIGHTS[self.chord][candidates%12]
            delta=candidates-last
            scores=.8*key[candidates%12]+.65*consonant-.08*abs(candidates-pitch)-.10*abs(candidates-66)
            scores-=1.3*(delta==0)+2.3*(abs(delta)>8)
            scores+=1.45*(candidates==pitch)
            guided=self.hints and 1<=self.count<=len(self.hints) and self.now-self.switch<4.2
            if guided:
                aim=self.hints[self.count-1]
                weight=1. if self.memory.repeat else .60
                scores+=weight*(3.9*(np.sign(delta)==np.sign(aim))-.40*abs(delta-aim))
                # Vary the answer's length and final interval rather than replaying the lick.
                if self.count==3:scores+=.51*consonant
            if self.variety and not guided and len(self.history)>=3:
                r=list(self.history)
                pitches=[q[1] for q in r]
                if None not in pitches[-3:]:
                    first,second=np.diff(pitches[-3:])
                    for j in range(3,len(pitches)):
                        a,b,c,d=pitches[j-3:j+1]
                        if None not in (a,b,c,d) and b-a==first and c-b==second:
                            scores-=3.05*(delta==d-c)
            pitch=int(candidates[scores.argmax()])
            self.line[-1]=pitch
        self.history.append((self.now,pitch))
        return [pitch],shape
