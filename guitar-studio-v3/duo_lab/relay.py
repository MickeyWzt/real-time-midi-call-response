"""Optional guitar relay. Real onsets arm it; a long breath starts it.
No device is opened here. The live stop command always takes precedence."""
from collections import deque
from dataclasses import replace
import numpy as np
from fy.cpu import Motion
from fy.hands import Hands
from .solo_form import Solo,label

class Relay:
    solo_factory=Solo

    def __init__(self,seed,style,release):
        self.solo=None
        self.style=style
        self.seed=seed
        self.release=release
        self.motion=Motion()
        self.hands=Hands(seed+33)
        self.trace=[]
        self.sessions=0
        self.sleep_to=-1.
        self.returned=None
        self.floor=-76.
        self.back=0
        self.reset(-1.)

    def reset(self,now):
        self.onsets=deque(maxlen=48)
        self.chords=deque(maxlen=64)
        self.periods=deque(maxlen=40)
        self.top=deque(maxlen=8)
        self.phase=None
        self.last_attack=now
        self.last_active=now
        self.strong=-80.
        self.armed=False
        self.voiced=0
        self.colour=None

    def mark(self,now,kind,**extra):
        self.trace.append(dict(t=round(now-.04,5),kind=kind,**extra))
        self.trace=self.trace[-64:]

    def blocked(self,now):
        return self.solo is not None or now<self.sleep_to

    def before(self,d,now,db,rise,heard):
        if self.solo is None:return
        # Only use the actual input. AI output and an expiring harmony tracker
        # must never count as the player resuming.
        threshold=max(-57.,self.floor+9.,self.strong-27.)
        # A change in room noise can cross a level threshold for several
        # blocks. Ask for pitch evidence or a substantial played transient.
        played=db>threshold and (float(heard.max())>.43 or db>max(-44.,self.strong-18.))
        self.back=self.back+1 if played else 0
        if self.back>=2 or (self.back and (rise>.26 or db>threshold+5)):
            self.release(d.synth,now+.04,.070)
            self.mark(now,'return',bar=self.solo.bar+1,db=round(db,2))
            self.solo=None
            self.sleep_to=now+.20
            self.returned=now
            self.reset(now)
            self.back=0
            d.line.clear()
            d.phrase_times.clear()
            d.earshot.events.clear()
            d.next_pause=0.
            d.arc=0
            d.last=now
        else:
            self.floor=.994*self.floor+.006*min(db,self.floor+4.)

    def observe(self,d,now,db,heard):
        self.strong=max(db,self.strong-.055)
        real=db>max(-58.,self.strong-21.)
        if real:self.last_active=now
        if real and heard.max()>.57 and d.chord is not None:
            self.voiced=min(80,self.voiced+1)
            self.colour=d.colour.copy()
            if round(now*25)%4==0:self.chords.append(d.chord)
            i=int(np.argmax(heard))
            if heard[i]>.72 and (not self.top or self.top[-1]!=40+i):
                self.top.append(40+i)
        if d.pulse.locked and d.pulse.conf>.63 and real:
            self.periods.append(d.pulse.period)
            self.phase=d.pulse.phase
        contact=max(d.earshot.last_on,d.pulse.attacks[-1] if d.pulse.attacks else -100.)
        if contact>self.last_attack+.095 and now-contact<.16 and db>max(-57.,self.strong-23.):
            self.last_attack=contact
            self.onsets.append(contact)
        while self.onsets and now-self.onsets[0]>16.:self.onsets.popleft()
        if (not self.armed and len(self.onsets)>=4 and self.onsets[-1]-self.onsets[0]>=1.56
                and self.voiced>=16 and self.colour is not None and self.chords):
            self.armed=True
            self.mark(now,'armed')
        if not self.armed:return
        period=float(np.clip(np.median(self.periods),.405,.90)) if self.periods else .60
        rest=now-self.last_attack
        if rest<max(1.42,period*2.35) or now-self.last_active<.52:return
        if db>max(-56.,self.strong-21.):return
        # Beat phase is frozen before the input goes silent. Wait no longer
        # than a single beat for an aligned first note.
        target=now+.04
        if self.phase is not None:
            target+=(self.phase-target)%period
        self.sessions+=1
        self.floor=max(-78.,min(db,self.strong-21.))
        phrase=list(self.top) if len(self.top)>=4 else d.line[-5:]
        self.solo=self.solo_factory(self.seed+89*self.sessions,self.style,target,period,
                       self.colour,list(self.chords),phrase,.485,self.hands,self.motion)
        self.mark(now,'takeover',first=round(target-.04,5),tonic=label(self.solo.tonic),
                  bpm=round(60/self.solo.grid,2),last_attack=round(self.last_attack-.04,4))

    def rejoin(self,d,now,notes,out):
        if self.returned is None:return notes
        dt=now-self.returned
        if notes or dt>1.55:
            self.returned=None
            return notes
        # The general startup policy can wait for several beats for a
        # peak. After returning a solo, a quiet bass anchor is sufficient.
        if (dt<.54 or d.chord is None or d.role!='support' or d.belief>.23
                or d.raw>.20 or d.cue.value>.30 or now-d.active>.045
                or now-d.touch>.11 or d.count or now-d.switch<.24):
            return notes
        suggestion=out.copy()
        suggestion[2]=0.
        contact=d.perform(now,suggestion,now-d.last,d.prev[1],float(d.peak-6))
        if not contact:return notes
        self.returned=None
        bass=replace(contact[0],velocity=max(.11,contact[0].velocity*.81),hold=min(.60,contact[0].hold))
        log=d.log[-1]
        log.update(rejoined=True,handoff=True,recall=False,pulse=None)
        log['notes']=log['notes'][:1]
        log['notes'][0].update(velocity=round(bass.velocity,4),hold=round(bass.hold,4))
        return [bass]

    def after(self,d,now,db,heard,notes,out):
        notes=self.rejoin(d,now,notes,out)
        if self.solo is None and now>=self.sleep_to:
            self.observe(d,now,db,heard)
        if self.solo is None:return notes
        if self.solo.when>=now+.08-1e-8:return []
        at=max(self.solo.when,now+.04)
        self.solo.when=at
        sounds,info=self.solo.note()
        # Keep the bass ringing between treble notes. Damp it at the next bar.
        keep=[a.string for a in sounds]
        if info['slot']:keep+=[0,1]
        self.release(d.synth,at,.066,keep)
        d.log.append(dict(at=round(at,5),heard_through=round(now,5),role='solo',
                          notes=[dict(string=6-a.string,pitch=a.pitch,delay=round(a.time-at,5),
                                      hold=round(a.hold,4),velocity=round(a.velocity,4)) for a in sounds],**info))
        return sounds
