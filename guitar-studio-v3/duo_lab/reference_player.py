"""Causal rendering with a learned prior over the combined sound of the players.

No reference audio or path is needed during a live take. The role, pitch and
fingering model is unchanged from trial 01. The new layer handles phrasing.
"""
from collections import deque
from dataclasses import replace
import numpy as np
from .partner import Partner,TrialDuet
from .reference_fit import Style
from fy.ear import BLOCK,SR

class JointEvents:
    """Approximate the merged accents, avoiding double counts on close strums."""
    def __init__(self):
        self.events=deque(maxlen=64)
        self.window=np.zeros(840,'f')
        self.taper=np.hanning(840).astype('f')
        self.recent=deque([np.zeros(380)]*2,maxlen=2)
        self.last=0.
        self.prev=0.
        self.last_on=-10.
        self.peak=.001
        self.level=.005
        self.strength=deque(maxlen=24)
        self.noise=0.

    def listen(self,x,now):
        # 70 ms ending window, 10 ms hop. The labelled peak is known only
        # after observing a fall. Never schedule anything at this past time.
        for j,part in enumerate(x.reshape(4,120,4).mean(2)):
            self.window[:-120]=self.window[120:]
            self.window[-120:]=part
            spec=abs(np.fft.rfft(self.window*self.taper,1024))[6:386]
            self.level=max(.003,.996*self.level,float(spec.max()))
            s=np.log1p(29*spec/self.level)
            flux=float(np.mean(np.maximum(0.,s-self.recent[0])))
            self.recent.append(s)
            b=self.last
            self.peak=max(.989*self.peak,b)
            self.noise=.956*self.noise+.044*flux
            t=now-.04+(j+1)*.01-.041
            if (b>self.prev and b>=flux and b>max(self.noise*1.4,.17*self.peak,.008)
                    and t-self.last_on>=.103):
                level=10*np.log10(1.e-10+float(self.window@self.window)/len(self.window))
                self.strength.append(level)
                center=float(np.median(self.strength))
                self.add(t,float(np.clip(level-center,-8.,6.)),'partner')
                self.last_on=t
            self.last,self.prev=flux,b

    def add(self,t,level,source):
        self.events.append((t,level,source))

    def history(self,t):
        # The player's already scheduled responses and observed audio can
        # arrive in a different order. Merge first, then count the gestures.
        seq=[]
        for e in sorted(self.events):
            if e[0]>=t or t-e[0]>5.:continue
            if seq and e[0]-seq[-1][0]<.096:
                if e[1]>seq[-1][1]:seq[-1]=(seq[-1][0],e[1],e[2])
            else:seq.append(e)
        count=sum(t-a<=2. for a,b,c in seq)
        if not seq:return count,[.28],0.
        gaps=np.diff([e[0] for e in seq[-6:]]+[t]).tolist()
        return count,gaps,seq[-1][1]


def hold_time(planned,drop):
    # An interval in a multi-string texture is not the lifetime of a note.
    # Keep the performer's duration as the anchor. Shape it by the fraction
    # of amplitude left in the example. The next pluck still damps its string.
    remaining=10**(-drop/20.)
    return float(np.clip(planned*(.72+.88*remaining),.13,1.4))


class StylePartner(Partner):
    def __init__(self,style,seed,brush):
        super().__init__(seed,brush,'full')
        self.style=style
        self.earshot=JointEvents()
        self.dynamic_rng=np.random.default_rng(seed+9401)
        hist=style.p['counts']
        self.percent=np.cumsum(hist)/hist.sum()
        self.skipped=0
        self.wait_until=0.

    def perform(self,now,out,gap,prev,db):
        # Action times include the one staged output block. Estimate what
        # the COMBINED stream would contain if this candidate joined it.
        at=now+.04
        count,gaps,level=self.earshot.history(at)
        busy=self.percent[min(count,len(self.percent)-1)]
        prob=self.style.probabilities(gaps,level)
        separation=float(prob@self.style.p['intervals'])
        if self.count and not (self.hints and self.count<=3):
            if now<self.wait_until:return []
            if gap<1.18 and (busy>.92 or (busy>.73 and gap<.67 and prev<.56)):
                self.skipped+=1
                self.wait_until=now+min(.33,separation*.76)
                return []
        hits=super().perform(now,out,gap,prev,db)
        if not hits:return hits
        mark=self.dynamic_rng.choice(len(prob),p=prob)
        d=float(self.style.p['intervals'][mark])
        accent,fall=self.style.accent_and_release(gaps,level,d,self.dynamic_rng)
        # Avoid masking the other player as the total onset count approaches
        # the upper tail of the examples. Use the same gain for an entire brush.
        accent-=2.6*max(0.,busy-.45)
        drive=10**(accent/20.)
        result=[]
        for n in hits:
            v=float(np.clip(n.velocity*drive,.105,.88))
            hold=hold_time(n.hold,fall)
            result.append(replace(n,velocity=v,hold=hold))
        event=self.log[-1]
        for row,n in zip(event['notes'],result,strict=True):
            row.update(velocity=round(n.velocity,4),hold=round(n.hold,4))
        event.update(gestures_in_2s=int(count),expected_gap=round(separation,4),
                     level_change_db=round(accent,3),fall_db=round(fall,3))
        self.earshot.add(at,accent,'self')
        return result


class StyleDuet(TrialDuet):
    def __init__(self,instrument='nylon',seed=7,brush=False,style=None):
        super().__init__('full',seed,instrument,brush)
        self.decoder=StylePartner(style if style is not None else Style.load(),seed,brush)

    def step(self,x):
        if x.shape!=(BLOCK,) or not np.isfinite(x).all():raise ValueError('expected finite audio block')
        self.decoder.earshot.listen(x,(self.frames+1)*BLOCK/SR)
        return super().step(x)
