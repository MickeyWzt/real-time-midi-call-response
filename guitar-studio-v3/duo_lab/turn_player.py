"""Live trial 04. Fast role evidence plus an optional soft articulation cue."""
from dataclasses import replace
import numpy as np
from .reference_fit import Style
from .reference_player import StyleDuet,StylePartner
from .turn_probe import Cue
from .turn_space import Space
from fy.ear import BLOCK,SR

class Watch:
    def __init__(self,base):
        self.base=base
        self.cue=Cue()

    def step(self,features):
        self.cue.push(features[0])
        return self.base.step(features)

class TurnPartner(StylePartner):
    def __init__(self,style,seed,brush,cue,space):
        super().__init__(style,seed,brush)
        self.cue=cue
        self.space_cue=space
        self.evidence=0
        self.raw=.5
        self.caution=False
        self.forgone=0

    def advance(self,now,out,role,heard,db,rise):
        self.raw=role
        fast=self.cue.value
        active=db>max(-60.,self.peak-20)
        vote=(int(fast>.84)-int(fast<.16)) if active else 0
        self.evidence=(self.evidence+vote if self.evidence*vote>0 else vote)
        if not active:self.evidence=0
        # Back off on a possible solo immediately. Changing roles needs
        # sustained evidence. A quiet hole alone cannot promote the AI.
        self.caution=active and (
            (self.role=='lead' and (fast<.76 or role<.76)) or
            (self.role=='support' and (fast>.42 or role>.57)))
        fused=role
        if active:
            agree=abs(self.evidence)>=3
            alpha=.72 if agree else .32
            fused=role*(1.-alpha)+alpha*fast
            if ((self.role=='lead' and fast<.14 and role<.26) or
                (self.role=='support' and fast>.86 and role>.74)):
                # A clear change in both time scales can break the older
                # role's inertia without waiting for a full new phrase.
                self.belief=.17*self.belief+.83*fused
            if agree and (self.evidence<=-3 and self.role=='lead' or self.evidence>=3 and self.role=='support'):
                if (abs(fast-role)<.71 or abs(self.evidence)>=5):
                    self.belief=.40*self.belief+.60*fast
                    fused=.85*fast+.15*role
        return super().advance(now,out,fused,heard,db,rise)

    def perform(self,now,out,gap,prev,db):
        if self.caution and now>self.switch+.04 and self.count:
            self.forgone+=1
            return []
        change=self.incoming and self.count==0
        hits=super().perform(now,out,gap,prev,db)
        if not hits:return hits
        event=self.log[-1]
        pause=self.space_cue.prob if self.space_cue is not None else 0.
        # Never mute or introduce a note solely on this weak mixed-audio
        # estimate. Soften crowded phrase endings, and ease into a new role.
        rest=min(1.,max(0.,(pause-.30)/.21))
        attenuation=(1.7 if change and self.role=='support' else .65 if change else 0.)
        if not change and gap<.68:
            attenuation+=rest*(2.25 if self.role=='lead' else 1.45)
        factor=10**(-attenuation/20.)
        notes=[replace(n,velocity=float(max(.09,n.velocity*factor))) for n in hits]
        for n,item in zip(notes,event['notes'],strict=True):item['velocity']=round(n.velocity,4)
        event.update(fast=round(self.cue.value,4),slow=round(self.raw,4),
                     pause=round(pause,4),soften_db=round(attenuation,3))
        return notes

class TurnDuet(StyleDuet):
    def __init__(self,instrument='nylon',seed=7,brush=False,style=None,expression=True):
        super().__init__(instrument,seed,brush,style)
        self.cpu=Watch(self.cpu)
        self.space_cue=Space() if expression else None
        self.decoder=TurnPartner(self.decoder.style,seed,brush,self.cpu.cue,self.space_cue)
        self.in_peak=.01
        self.out_peak=.01

    def step(self,x):
        if x.shape!=(BLOCK,) or not np.isfinite(x).all():raise ValueError('expected finite audio block')
        if self.space_cue is not None:
            self.in_peak=max(.006,.995*self.in_peak,float(abs(x).max()))
            self.out_peak=max(.006,.995*self.out_peak,float(abs(self.pending).max()))
            # Pending is the output sent during this very input block.
            combined=x+.68*self.pending*min(2.,self.in_peak/self.out_peak)
            self.space_cue.push(combined,(self.frames+1)*BLOCK/SR)
        return super().step(x)
