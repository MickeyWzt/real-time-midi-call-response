"""Trial 05: connected phrases, plus an optional handoff to an autonomous player."""
from collections import deque
from dataclasses import replace
import numpy as np
from fy.ear import SR
from fy.music import SCALES,TRIADS
from .turn_player import TurnPartner,TurnDuet

def release(bank,at,seconds,except_strings=()):
    """Fade only unrendered tails, never rewrite an earlier block."""
    for string,(start,wave) in list(bank.voices.items()):
        if string in except_strings:continue
        i=max(bank.cursor,round(at*SR))-start
        if i<0:
            del bank.voices[string]
            continue
        n=min(len(wave)-i,round(seconds*SR))
        if n>0:
            wave=wave[:i+n]
            wave[i:]*=np.cos(np.linspace(0,np.pi/2,n))**2
            bank.voices[string]=start,wave

class AirPartner(TurnPartner):
    def __init__(self,style,seed,brush,cue,space,synth,relay=None):
        super().__init__(style,seed,brush,cue,space)
        self.synth=synth
        self.relay=relay
        self.phrase_times=deque(maxlen=9)
        self.busy=False
        self.recent=deque(maxlen=5)
        self.prev_role=None
        self.arc=0
        self.next_pause=0.
        self.plan=np.random.default_rng(seed+273)
        self.barsize=3

    def advance(self,now,out,role,heard,db,rise):
        self.recent.append(self.cue.value)
        before=self.role
        if self.relay is not None:self.relay.before(self,now,db,rise,heard)
        notes=super().advance(now,out,role,heard,db,rise)
        if before!=self.role and not notes:self.phrase_times.clear()
        if self.relay is not None:notes=self.relay.after(self,now,db,heard,notes,out)
        return notes

    def perform(self,now,out,gap,prev,db):
        if self.relay is not None and self.relay.blocked(now):return []
        lead=self.role=='lead'
        switch=self.incoming and self.count==0
        # A quiet transition used to remove caution for the next attack.
        if not switch and lead and self.count:
            if self.cue.value<.80 or self.raw<.78 or np.mean(self.recent)<.61:
                self.forgone+=1
                return []
        if not lead and (self.cue.value>.52 or self.raw>.48):
            self.forgone+=1
            return []
        if switch and not lead and max(self.raw,self.cue.value)>.30 and now-self.switch<.17:
            return []
        at=now+.04
        heard=[t for t,a,k in self.earshot.events if k=='partner' and t>at-2.]
        rate=len(heard)
        self.busy=rate>=6 or (len(heard)>=3 and heard[-1]-heard[-3]<.59)
        beat=float(np.clip(self.pulse.period if self.pulse.locked else .55,.39,.8))
        if self.role!=self.prev_role or gap>max(1.2,beat*2.3):self.phrase_times.clear()
        if self.role!=self.prev_role:
            self.arc=0
            self.next_pause=0.
        self.prev_role=self.role
        if lead and not switch and self.count:
            if now<self.next_pause and self.busy:return []
            recent=sum(at-t<1.95 for t in self.phrase_times)
            # No need to shadow all the eighths of a moving lower part.
            minimum=min(.72,beat*.91) if self.busy else .285
            if rate>=8:minimum=max(minimum,.485)
            if recent>=3 and self.busy:minimum=max(minimum,beat*1.70)
            if recent>=4:minimum=max(minimum,.74)
            if gap<minimum-.014:
                self.forgone+=1
                return []
        notes=super().perform(now,out,gap,prev,db)
        if not notes:return notes
        if lead:
            self.phrase_times.append(at)
            self.arc+=1
            end=self.arc>=self.barsize
            if end:
                self.arc=0
                self.barsize=int(self.plan.choice([2,3,4],p=[.38,.43,.19]))
                self.next_pause=now+beat*(2.32 if rate>=8 else 1.64)
            release(self.synth,at,.057 if self.busy else .103,[n.string for n in notes])
            factor=(.87 if self.busy else .97)*(.90 if end else 1.)
            cap=np.clip(beat*1.45,.48,.92) if self.busy else .94
            notes=[replace(n,velocity=max(.105,n.velocity*factor),
                           hold=float(np.clip(n.hold*(1.23 if end else .90),.36 if self.busy else .29,cap))) for n in notes]
        else:self.phrase_times.clear()
        event=self.log[-1]
        event.update(human_attacks_2s=rate,restraint=self.busy)
        for row,n in zip(event['notes'],notes,strict=True):
            row.update(velocity=round(n.velocity,4),hold=round(n.hold,4))
        return notes

    def tune(self,pc,interval,hold):
        last=self.line[-1] if self.line else None
        pitches,shape=super().tune(pc,interval,hold)
        if not self.busy or (self.hints and self.count<=len(self.hints)):return pitches,shape
        # Respect the policy's melody while steering away from sustained
        # seconds and unisons in the same register as the other guitarist.
        chosen=pitches[0]
        cand=np.arange(60,77)
        keysig=SCALES[(SCALES@self.colour+.25*self.colour).argmax()]
        stable=np.isin(cand%12,TRIADS[self.chord])
        near=np.minimum(1.,self.human*1.4)
        burden=2.3*near[cand-40]+2.6*(near[cand-41]+near[cand-39])
        burden+=.20*np.maximum(0,66-cand)
        dist=np.abs(cand-chosen)
        cost=.14*dist+burden+2.3*(1-keysig[cand%12])-(1.48 if self.arc==0 or self.arc+1>=self.barsize else .68)*stable-.52*(dist==0)
        if last is not None:
            cost+=.38*np.maximum(0,np.abs(cand-last)-4)+1.72*(cand==last)
        if len(self.line)>3:cost+=.73*(cand==self.line[-3])
        best=int(cand[cost.argmin()])
        self.line[-1]=best
        return [best],shape

class AirDuet(TurnDuet):
    def __init__(self,instrument='nylon',seed=7,brush=False,style=None,expression=True,relay=False):
        super().__init__(instrument,seed,brush,style,expression)
        if relay:
            from .relay import Relay
            relay=Relay(seed,self.decoder.style,release)
        self.decoder=AirPartner(self.decoder.style,seed,brush,self.cpu.cue,self.space_cue,self.synth,relay or None)
