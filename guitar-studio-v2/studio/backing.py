"""Causal rhythm guitarist. No end-of-phrase handoff in this mode."""
from __future__ import annotations
from collections import deque
from functools import lru_cache
import math
import numpy as np
from . import pitch
from . import follow
from .features import change_rate
from .strings import TUNING,NAMES
from .instrument import bank,SR

# Evidence from played pitch classes. Root and fifth are safe under ambiguity.
TRIADS=[(root,third) for root in range(12) for third in (4,3)]
WEIGHT=np.array([[{0:1.,third:.95,7:.85,2:.05,10:.05,11:.05}.get((n-r)%12,-.38)
                   for n in range(12)] for r,third in TRIADS])


def harmony(past,now,step,previous=None):
    energy=np.zeros(12)
    for at,notes,root,strength in past:
        w=math.exp(-max(0.,(now-at)/step)*.80)*strength
        for n in notes:energy[n%12]+=w/len(notes)
        if root>=0:energy[root]+=.45*w
    energy/=max(.00001,energy.sum())
    score=WEIGHT@energy
    if previous:
        for k,(root,third) in enumerate(TRIADS):
            if root==previous[0]:score[k]+=.11 if third==previous[1] else .08
    index=int(np.argmax(score))
    root,third=TRIADS[index]
    if energy[(root+third)%12]<.115 or energy[root]<.09:third=0
    return root,third


def voicing(root,third,upper,last,lead):
    # Neighbouring strings and a common hand position. Never double the lead in its octave.
    variants=[]
    for base in (0,1,2):
        low=TUNING[base]+(root-TUNING[base])%12
        if low>54:continue
        fret=low-TUNING[base]
        end=low+(12+third if third else 12)
        grip=((base,low),(base+1,low+7),(base+2,end))
        if max(n-TUNING[s] for s,n in grip)>18:continue
        # A major/minor third is easier one string farther up the neck.
        if third:
            s=base+3
            p=end-TUNING[s]
            if 0<=p<=18 and abs(p-fret)<=3:grip=(*grip[:2],(s,end))
            else:grip=grip[:2]
        cost=.55*abs(low-last)+.18*fret+max(0,low+7-lead)*.64
        variants.append((cost,grip))
    grip=min(variants)[1]
    if not upper:return grip[:1],grip[0][1]
    if len(grip)==3 and grip[2][1]>lead-2:return grip[:2],grip[0][1]
    return grip[1:] if len(grip)==3 else grip,grip[0][1]


@lru_cache(128)
def pluck(family,s,n,layer,sr):
    lib=bank(family)
    key=lib.closest(s,n,layer)
    info=lib.info[key]
    a=max(0,info['onset']-50)
    x=lib.read(key)[a:a+int(SR*1.21)]
    ratio=2.**((n-key[1]-info['cents']/100)/12.)
    y=np.interp(np.arange(0,len(x)-1,ratio),np.arange(len(x)),x).astype('f')
    y=change_rate(y,SR,sr)
    # A common RMS for each pluck and limited crest factor, without saturation.
    y/=max(.001,np.std(y[:round(.085*sr)]),np.max(np.abs(y))*.16)
    return y


def strike(grip,family,layer,sr,span,level,up):
    samples=max(1,round(sr*span))
    x=np.zeros(samples,'f')
    for i,(s,n) in enumerate(reversed(grip) if up else grip):
        at=round(sr*i*(.009 if up else .013))
        y=pluck(family,s,n,layer,sr)
        count=min(len(y),samples-at)
        if count>0:x[at:at+count]+=y[:count]*(.92**i)
    x*=level/math.sqrt(len(grip))
    x*=min(1.,.49/max(float(np.max(np.abs(x))),.0001))
    cut=min(len(x)//2,round(sr*min(.19,span*.60)))
    x[-cut:]*=np.cos(np.linspace(0,np.pi/2,cut))**2
    x[:32]*=np.linspace(0,1.,32)
    return x


class Backing:
    def __init__(self,deck,settings,book,reference):
        self.deck=deck
        self.sr=deck.sr
        self.settings=settings
        self.clock=deck.drums
        self.rhythm=self.clock.config
        self.step=self.clock.step
        self.origin=0 if self.rhythm.enabled else None
        self.next=0
        self.hits=0
        self.history=deque(maxlen=44)
        self.tracker=follow.Tracker()
        self.memory=None
        self.learned=None
        self.late=0
        self.damped=0
        self.bass=None
        self.attacks=deque(maxlen=14)
        self.last_power=0.
        self.last_read=0
        self.active=-10*self.sr
        self.chord=None
        self.last_low=46
        self.last_note=-10*self.sr
        self.last_label=''
        self.was_playing=False
        self.start=None
        self.muted=False
        self.book=book
        self.reference=reference
        self.family='electric'
        self.layer=1
        self.gate_factor=1.
        self.accent=1.
        self.message='等待旋律'
        self.stroke_log=deque(maxlen=128)
        self.select_voice()

    def select_voice(self):
        group=self.book.memory if self.book else None
        if group is not None and self.memory is group:return
        self.memory=group
        self.learned=None
        if group and group.styles:
            self.gate_factor=float(np.clip(.81+.22*np.median([s['gate'] for s in group.styles]),.85,1.07))
            self.accent=float(np.clip(.81+np.median([s['accent'] for s in group.styles]),.85,1.18))
        if self.reference:
            self.family,self.layer=self.reference.family,self.reference.pickup
        elif self.settings.tone!='auto':
            self.family=self.settings.tone if self.settings.tone in ('steel','nylon') else 'electric'
        elif group and group.matching and group.tones:
            from .personal import stable
            matched=stable(group.tones)
            if matched:
                self.family=matched[0]['family']
                self.layer=int(round(np.median([r['pickup'] for r in matched])))
                from . import earmatch
                fit=earmatch.fit(matched,'backing')
                if fit.ready:self.learned=fit
        if self.family!='electric':self.layer=1

    def cue(self):
        self.muted=not self.muted
        if self.muted:
            self.deck.release_band()
            self.message='伴奏已暂停'

    def reset(self):
        self.history.clear()
        self.bass=None
        self.tracker=follow.Tracker()
        self.attacks.clear()
        self.active=-10*self.sr
        self.start=None
        self.chord=None
        self.last_power=0.
        if not self.rhythm.enabled:self.origin=None
        self.deck.release_band()

    def archive(self,ring,end,carry=False):
        if self.start is None:return
        if self.book and self.book.owner and self.book.owner['learning'] and end-self.start>=.32*self.sr:
            self.book.save('跟弹原声',ring.read(self.start,end),self.sr,background=True,
                           locked=self.reference is not None,tone=self.settings.tone)
        self.start=end if carry else None

    def _read(self,ring,at,f):
        y=ring.read(at-round(.094*self.sr),at)
        if len(y)<.065*self.sr:return
        part=change_rate(y,self.sr,12000)
        r=pitch.identify(part,np.zeros(15))
        if r is None or (r.monophonic<.36 and r.support<.49):return
        notes=tuple(n for s,n in r.strings)
        power=min(1.,f.level/max(f.gate*1.5,self.last_power*.45))
        self.history.append((at,notes,r.root,power))
        if self.tracker and self.bass:self._listen_to_bass(at)
        if not self.rhythm.enabled and self.origin is None:
            self.origin=self.attacks[0] if self.attacks else max(0,at-round(self.sr*.07))
            self.next=0

    def _listen_to_bass(self,at):
        # A downbeat may have been scheduled before the new melody was audible.
        # Fade the outgoing bass if two consecutive observations confirm a clash.
        struck,root=self.bass
        if at-struck<.115*self.sr or len(self.history)<2:return
        if at-struck>1.1*self.step:
            self.bass=None
            return
        def conflict(frame):
            when,notes,r,w=frame
            if when-struck<.045*self.sr or w<.50:return None
            key=r if r>=0 else notes[0]%12
            if (key-root)%12 in (1,6,11):return key
            return None
        note=conflict(self.history[-1])
        if note is None or conflict(self.history[-2])!=note:return
        if at-self.history[-2][0]>.11*self.sr:return
        # Never write into a buffer that the audio thread might already be reading.
        queued=list(self.deck.band_notes)
        for i,(start,y) in enumerate(queued):
            if start!=struck:continue
            pos=max(at,self.deck.now)-struck
            if len(y)-pos<.065*self.sr:return
            z=y.copy()
            t=np.minimum(1.,np.arange(len(y)-pos)/(.085*self.sr))
            z[pos:]*=.27+.73*np.cos(t*np.pi*.5)**2
            queued[i]=(start,z)
            self.deck.band_notes=tuple(queued)
            self.damped+=1
            self.bass=None
            break

    def _time(self,at):
        if self.rhythm.enabled or self.origin is None or len(self.attacks)<4:return
        spans=np.diff(self.attacks)
        candidates=spans[spans>.10*self.sr]
        if len(candidates)<3:return
        ratios=candidates/self.step
        units=np.array([.25,.5,1.,1.5,2.])
        best=units[np.argmin(abs(np.log2(ratios[:,None]/units)),axis=1)]
        estimates=candidates/best
        beat=float(np.median(estimates[-7:]))
        if np.median(abs(estimates[-7:]-beat))>.095*beat:return
        offset=at-self.origin
        phase=offset/self.step
        delta=np.clip(round(phase*2)/2-phase,-.07,.07)*self.step
        self.step=float(np.clip(self.step*.73+beat*.27,self.sr*60/220,self.sr*1.5))
        self.origin=at-phase*self.step-delta*.27

    def _schedule(self,at):
        if self.origin is None or self.muted or len(self.history)<2:return
        if at-self.history[-1][0]>.29*self.sr or at-self.active>.12*self.sr:return
        now=max(self.deck.now,at)
        pattern=self.rhythm.comp
        # Locate the next cell directly, including after a long silence.
        earliest=max(self.next,math.floor((now-self.origin)/(self.step*self.rhythm.beats))*len(pattern))
        for index in range(earliest,earliest+len(pattern)+1):
            bar,i=divmod(index,len(pattern))
            beat,upper,weight=pattern[i]
            due=round(self.origin+(bar*self.rhythm.beats+beat)*self.step)
            if due<now:continue
            if due-now>.055*self.sr:return
            self.next=index+1
            if due-self.last_note<.11*self.sr:return
            data=[((due-t)/self.sr,notes,r,w) for t,notes,r,w in self.history]
            prediction=self.tracker.decide(data,self.step/self.sr,beat,due/self.sr,self.chord) if self.tracker else None
            root,third=prediction or harmony(self.history,at,self.step,self.chord)
            self.chord=(root,third)
            lead=max(self.history[-1][1])
            grip,self.last_low=voicing(root,third,upper,self.last_low,lead)
            if beat==0:self.select_voice()
            # Thin the guitar under a stream of rapid melody attacks.
            density=sum(at-t<self.step for t in self.attacks)
            if density>=4 and upper and weight<.72:return
            span=.40 if self.rhythm.style=='funk' else .74 if upper else 1.05
            span*=self.gate_factor
            gain=np.clip(self.last_power*1.18,.028,.125)*(1.-self.accent*(1.-weight))*(.82 if density>=3 else 1.)
            y=strike(grip,self.family,self.layer,self.sr,max(.11,span*self.step/self.sr),gain,beat%1!=0)
            if self.learned:
                from . import earmatch
                timbre=earmatch.condition(self.learned,max(n for _,n in grip),float(len(grip)>1))
                y=earmatch.apply(y,self.sr,[0.],timbre)
                y*=min(1.,.49/max(float(np.max(np.abs(y))),.0001))
            if due<self.deck.now:
                self.late+=1
                return
            self.deck.band_notes=tuple((t,x) for t,x in self.deck.band_notes if t+len(x)>now)+((due,y),)
            self.last_note=due
            self.bass=(due,root) if not upper else None
            self.last_label=NAMES[root]+{0:'5',3:'m',4:''}[third]
            self.stroke_log.append((due,self.last_label,grip))
            self.hits+=1
            return

    def listen(self,f,ring):
        at=f.at
        self.last_power=max(f.level,self.last_power*.984)
        if f.active and not f.leaked:
            if self.start is None:self.start=max(0,ring.low,at-round(.065*self.sr))
            self.active=at
            if f.strike:
                self.attacks.append(at)
                self._time(at)
            if at-self.last_read>=.06*self.sr:
                self.last_read=at
                self._read(ring,at,f)
        silent=at-self.active
        if self.start is not None:
            if silent>.55*self.sr:self.archive(ring,at)
            elif at-self.start>=12*self.sr:self.archive(ring,at,True)
        if silent>max(.72*self.sr,1.6*self.step) and self.history:
            self.history.clear()
            self.attacks.clear()
            self.tracker=follow.Tracker()
            self.chord=None
            if not self.rhythm.enabled:self.origin=None
        self._schedule(at)
        self.was_playing=not self.muted and any(t<=at<t+len(x) for t,x in self.deck.band_notes)
        self.message=('伴奏已暂停' if self.muted else '等待旋律' if silent>.38*self.sr else
                      '辨认旋律' if len(self.history)<2 else '跟弹 '+self.last_label if self.was_playing else '等待拍点')

    def describe(self):
        return dict(hits=self.hits,family=self.family,muted=self.muted,chord=self.last_label,late=self.late,
                    references=self.learned.rounds if self.learned else 0,damped=self.damped,
                    status=self.message,bpm=round(60*self.sr/self.step,1))
