"""Air 05 listening and relay, performance 06. No future human frames."""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from fy.ear import SR,BLOCK
from fy.music import SCALES
from duo_lab.solo_form import label
from duo_lab.air_player import AirPartner,AirDuet,release
from .choice import Player,Situation
from .touch import PlayingStrings,LINK,NOISE,finger
from .body import AcousticStrings
from .last_block import LastBlock
from .nylon import Chamber
from .solo import FreeSolo
from .phrasing import groove

CHORD_CODES={label(i):i for i in range(24)}

def describe(m,at):
    return dict(string=6-m.string,pitch=int(m.pitch),delay=round(float(m.time-at),6),
                velocity=round(float(m.velocity),5),hold=round(float(m.hold),6),
                technique=m.kind,source=int(m.source),depth=round(float(m.depth),4),
                variant=int(m.take),tilt=round(float(m.tint),3))

class Performer(AirPartner):
    def setup(self,seed,style,output):
        self.output=output
        self.due=[]
        self.fingers=Player(seed,self.hands,style)
        self.queue=[]
        self.cut=0
        self.realized=0
        self.record=None
        self.last_audible=None
        self.previous_context=None
        self.ornaments=0
        self.last_block=LastBlock()

    def situation(self,event,now):
        at=event['at']
        role=event['role']
        solo=role=='solo'
        if solo:
            beat=60./event['tempo']
            phase=(event['slot']/4.)%1.
            human=0
        else:
            pulse=self.pulse
            beat=float(pulse.period) if pulse.locked else .575
            phase=((at-pulse.phase)/beat)%1. if pulse.locked else .125
            human=sum(t>now-2. and k=='partner' for t,a,k in self.earshot.events)
        caution=not solo and (self.caution or abs(self.cue.value-.5)<.22 or self.space_cue and self.space_cue.prob>.78)
        taking=bool(event.get('handoff') or event.get('rejoined'))
        busy=not solo and (self.busy or human>=6)
        chord=CHORD_CODES[event['chord']] if solo else self.chord
        scale=tuple(SCALES[self.relay.solo.key]) if solo else ()
        heard=[v for t,v,k in self.earshot.events if k=='partner' and t>=now-1.6] if not solo else []
        peer_db=float(np.mean(heard[-4:])) if heard else 0.
        return Situation(at,role,beat,float(phase),human,bool(busy),bool(caution),taking,
                         chord,event.get('cadence',False),event.get('slot',-1),
                         event.get('bar',0),event.get('density_section',-1),event.get('span',0.),scale,peer_db)

    def advance(self,now,out,role,heard,db,rise):
        if self.last_block is not None:self.last_block.commit(self,now,db)
        in_solo=self.relay is not None and self.relay.solo is not None
        old_role=self.role
        proposal=super().advance(now,out,role,heard,db,rise)
        solo=self.relay is not None and self.relay.solo is not None
        mode='solo' if solo else self.role
        changed=(in_solo!=solo or (not solo and old_role!=self.role))
        if changed:
            if in_solo or old_role=='lead':
                release(self.output,now,.064 if in_solo else .093)
            self.cut+=len(self.queue)
            self.queue.clear()
            self.fingers.clear()
            self.last_audible=None
        if self.queue and (not solo and (self.caution or now-self.active>.155)):
            self.cut+=len(self.queue)
            self.queue.clear()
        if self.queue and not solo and now-self.earshot.last_on<.108 and self.previous_context:
            # Don't start the optional return sweep against a new human note.
            cutoff=self.previous_context.at+.13
            self.cut+=sum(q.time>cutoff for q in self.queue)
            self.queue=[q for q in self.queue if q.time<=cutoff]
        if proposal:
            event=self.log[-1]
            c=self.situation(event,now)
            # Use exact contact time for scheduling. The log is rounded.
            at=float(min(n.time for n in proposal))
            c=replace(c,at=at)
            if self.queue:
                self.cut+=sum(q.time>=at for q in self.queue)
                self.queue=[q for q in self.queue if q.time<at]
            moves,choice,scores=self.fingers.place(proposal,c)
            active=self.last_audible
            # If the instrument was damped in the meantime, a left-hand
            # change would have no source. Revert to a soft finger pluck.
            if choice in LINK:
                high=max(moves,key=lambda n:n.pitch)
                prev=self.output.voices.get(high.string)
                if (active is None or active.pitch!=high.source or active.string!=high.string
                        or not prev or prev[0]+len(prev[1])<round(high.time*SR)+128):
                    moves=[finger(n) if n is high else n for n in moves]
                    choice='pick'
                    self.fingers.last=max(moves,key=lambda n:n.pitch)
                    if self.fingers.line.past:self.fingers.line.past[-1]=self.fingers.last
                    self.fingers.link_run=0
            if c.role in ('lead','solo'):
                keep=[n.string for n in moves if n.kind not in NOISE and n.time-at<.05]
                if solo and c.slot:keep.extend([0,1])
                release(self.output,at,.060 if solo or c.crowded else .11,keep)
            self.queue.extend(moves)
            event.update(at=round(at,6),technique=choice,placement=scores,
                         busy=c.crowded,caution=c.uncertain,peer=c.human,peer_db=round(c.peer_db,3),
                         intended=event['notes'],notes=[describe(n,at) for n in moves])
            self.previous_context=c
            if choice!='pick':self.ornaments+=1
        # No repeat or roll is scheduled more than one block ahead. A
        # returning player can cancel such contacts before they are rendered.
        limit=round((now+.08)*SR)
        due=[m for m in self.queue if round(m.time*SR)<limit]
        self.queue=[m for m in self.queue if round(m.time*SR)>=limit]
        self.realized+=len(due)
        if due:
            melodic=[m for m in due if m.kind not in NOISE]
            if melodic:
                keep=[m for m in melodic if not (mode=='solo' and m.kind=='roll')]
                if keep:self.last_audible=max(keep,key=lambda n:n.pitch)
        self.playing=mode
        self.due=due
        if self.last_block is not None:self.last_block.offer(self,proposal)
        return proposal

class TechniqueDuet(AirDuet):
    def __init__(self,instrument='nylon',seed=7,brush=False,style=None,expression=True,
                 relay=False,feel='natural',room=True,acoustic=True):
        super().__init__(instrument,seed,False,style,expression,relay)
        old=self.decoder
        if relay and feel!='simple':
            groove()
            old.relay.solo_factory=FreeSolo
        self.output=(AcousticStrings(seed=seed) if acoustic and instrument=='nylon' and feel!='simple'
                     else PlayingStrings(instrument,seed))
        self.motor=self.pending
        self.pending=self.output.block(BLOCK)
        self.decoder=Performer(old.style,seed,False,self.cpu.cue,self.space_cue,self.synth,old.relay)
        self.decoder.setup(seed,'rhythm' if brush else feel,self.output)
        self.chamber=Chamber() if room else None

    def step(self,x):
        # Same human microphone and same decision clock as 05. Its GRU
        # expects a plain rendering of its own planned notes. Keep that
        # efference copy private, so a nail, a knock or a mute cannot change
        # the next role prediction. Only the performed layer reaches the DAC.
        played=self.pending
        self.pending=self.motor
        super().step(x)
        self.motor=self.pending
        for note in self.decoder.due:
            self.output.add(note)
            if self.decoder.record is not None:
                actual=self.output.history[6 if note.kind in NOISE else note.string]
                self.decoder.record.append((self.decoder.playing,actual))
        self.pending=np.tanh(self.output.block(BLOCK)*.88)
        if self.chamber is not None:self.pending=self.chamber.step(self.pending)
        return played
