"""Real-time turn manager shared by hardware and deterministic replay tests.

Clocks are integer device samples. Preparation is speculative. A take can
still grow until the first actual playback sample. Audibility, not planning,
advances dialogue memory. Microphone packets continue throughout playback.
"""
from __future__ import annotations
from dataclasses import dataclass,replace
from collections import deque
import math
import numpy as np
from .transport import Ring,Slot,SessionTape
from .monitor import Activity
from .engine import respond,Context,PACING,MODES,TONE_NAMES
from .handoff import decide
from .timefeel import next_entry
from .rolling import PhraseCache
from .stream import Launch

POLICY=('dialogue','together')
MONITOR=('headphones','speakers')

@dataclass(frozen=True)
class Controls:
    mode:str='answer'
    tone:str='auto'
    pacing:str='natural'
    gate:float=-48.
    policy:str='dialogue'
    monitor:str='headphones'
    record:bool=False

    def __post_init__(self):
        if self.mode not in MODES or self.tone not in TONE_NAMES or self.pacing not in PACING:
            raise ValueError('接句方式、音色或等待时间无效。')
        if self.monitor not in MONITOR or self.policy not in POLICY:
            raise ValueError('请选择监听和合奏方式。')
        if not -79.<=self.gate<=-21.:raise ValueError('输入门限应在 -79 至 -21 dB 之间。')

@dataclass
class Proposal:
    start:int
    end:int
    revision:int
    ticket:object
    manual:bool
    together:bool
    reason:str
    launch:object=None
    extending:bool=False
    incomplete:bool=False

class Exchange:
    def __init__(self,deck,controls,pool,on_result,context=None,reference=None,*,prefetch=True,streaming=True,book=None):
        self.deck=deck;self.sr=sr=deck.sr
        if sr not in (44100,48000):raise ValueError('现场设备需要支持 44.1 或 48 kHz。')
        self.hop=sr//100
        self.controls=controls;self.pool=pool;self.on_result=on_result
        self.context=context or Context()
        self.reference=reference
        self.book=book
        self.tape=SessionTape(sr) if controls.record else None
        self.inputs=Ring(60*sr)
        self.outputs=Ring(2*sr)
        self.activity=Activity(sr,controls.gate,controls.monitor)
        self.status='listening'
        self.at=0
        self.begin=None
        self.last_strike=0
        self.last_active=0
        self.last_trace=0
        self.quiet_floor=self.activity.minimum*.46
        self.revision=0
        self.marks=deque(maxlen=44)
        self.pending=None
        self.ready=None
        self.slot=None
        self.audible=False
        self.last_plan=-sr
        self.last_backing=-sr*9
        self.deny=None
        self.overlay=None
        self.want_cue=False
        self.give_way=False
        self.interrupt=None
        self.arming=0
        self.release=0
        self.level=-96.
        self.peak=0.
        self.clip=False
        self.recent_tail=0.
        self.msg=''
        self.turns=0
        self.errors=0
        self.submitted=0;self.superseded=0;self.vetoes=0;self.yields=0
        self.records=deque(maxlen=600)
        self.timing={}
        self.peak_guard=0.
        self.gap_count=0
        self.last_result=None
        self.meters=deque(maxlen=800)
        self.force=False
        self.prefetch=prefetch
        self.prefix_job=None
        self.prefix_start=None
        self.cache=None
        self.last_prefix=0
        self.prefix_count=0
        self.reused=0
        self.streaming=streaming
        self.speed=1.
        self.extended=0
        self.shortened=0
        self.band=None
        if controls.policy=='together':
            from .drums import Drums,Rhythm
            from .backing import Backing
            if deck.drums is None:deck.drums=Drums(Rhythm(),sr)
            self.band=Backing(deck,controls,book,reference)

    def log(self,kind,**more):
        self.records.append(dict(kind=kind,sample=self.at,**more))

    def finish_capture(self):
        """A player may press stop before an answer, or in the middle of one."""
        if not self.book or not self.book.owner or not self.book.owner['learning']:return
        if self.band:
            self.band.archive(self.inputs,self.inputs.now)
            return
        def save(x):
            if len(x)>=.32*self.sr:
                self.book.save('现场原声',x,self.sr,background=True,
                               locked=self.reference is not None,tone=self.controls.tone)
        if self.audible and self.ready:save(self.ready[1].audio)
        if self.begin is not None:save(self.inputs.read(self.begin,self.inputs.now))

    def cue(self):
        if self.band:
            self.band.cue()
            return
        if self.slot and self.audible:self.give_way=True
        else:self.want_cue=True

    def _reset_phrase(self):
        self._forget()
        self.begin=None;self.revision+=1
        self.last_active=self.at;self.last_strike=self.at;self.peak=0.
        self.last_trace=self.at
        self.marks.clear();self.deny=None;self.want_cue=False;self.force=False
        self.arming=0;self.clip=False

    def _begin_phrase(self,at):
        self._forget()
        self.begin=max(self.inputs.low,at-round(.098*self.sr))
        self.last_active=self.at
        self.last_trace=self.at
        self.quiet_floor=max(self.activity.minimum*.46,2.45*self.activity.noise)
        self.last_strike=at
        self.peak=0.
        self.marks.clear()
        self.marks.append(at)
        self.revision+=1
        self.log('listen',first=at,clip_start=self.begin)

    def _forget(self):
        if self.prefix_job:self.prefix_job.cancel()
        self.prefix_job=None
        self.cache=None
        self.prefix_start=None
        self.last_prefix=self.at

    def _prefix(self):
        if self.prefix_job is not None:
            job=self.prefix_job
            if not job.done():return
            self.prefix_job=None
            try:
                prefix=job.result()
                if self.begin==self.prefix_start and self.pending is None:
                    self.cache=prefix
                    self.prefix_count+=1
            except Exception as exc:
                self.log('prefetch_failed',error=type(exc).__name__)
                self.cache=None
        if not self.prefetch or self.begin is None or self.pending or self.ready or self.slot:return
        age=(self.at-self.begin)/self.sr
        if self.at-self.last_prefix<self.sr*.97 or not 1.18<=age<=22.:return
        if self.begin<self.inputs.low or self.at-self.last_active>.04*self.sr:return
        # Prediction and background work share a single executor. There can
        # be only one outstanding snapshot. The callback never waits for it.
        self.prefix_start=self.begin;self.last_prefix=self.at
        cache=PhraseCache(self.cache)
        self.prefix_job=self.pool.submit(cache.prepare,self.inputs.read(self.begin,self.at),self.sr)

    def _invalidate(self,reason):
        self.revision+=1
        self.force=False
        if self.ready is not None and not self.ready[0].together and not self.audible:
            if self.slot:
                self.slot.cancel(reason)
            else:
                self.ready=None
                self.superseded+=1
                self.log('superseded',reason=reason)

    def _ticket(self,manual,together,reason):
        # Continuous playing is never forcibly cut into a replying turn.
        # Limit the synthesis lookback to keep long jams responsive.
        width=round((11.5 if together else 26.)*self.sr)
        start=max(self.inputs.low,self.begin,self.at-width)
        x=self.inputs.read(start,self.at)
        controls=self.controls
        if self.prefix_job:
            self.prefix_job.cancel();self.prefix_job=None
        version=self.revision
        def tail():
            heard=(max(self.last_active,self.last_trace)-start)/self.sr
            extra=.116 if controls.pacing=='quick' else .354 if controls.pacing=='patient' else .286
            return heard,extra
        launch=Launch(self.deck,start,self.speed,publish=self.streaming,tail=tail if reason=='ring' else None)
        def cancelled():
            return self.deck.closed or launch.closed or (
                    not launch.accepted and not together and self.revision!=version)
        cache=PhraseCache(self.cache if start==self.prefix_start else None)
        self.cache=cache;self.prefix_start=start;self.last_prefix=self.at
        job=self.pool.submit(respond,x,self.sr,controls.mode,self.context.count,
              context=self.context,tone=controls.tone,pacing=controls.pacing,
              gate_db=max(-88.,controls.gate-6.),support=together,manual=manual,
              name='现场演奏',reference=self.reference,cache=cache,cancelled=cancelled,launch=launch,
              personal=self.book.memory if self.book else None)
        self.pending=Proposal(start,self.at,self.revision,job,manual,together,reason,launch)
        self.submitted+=1;self.last_plan=self.at
        self.log('plan',revision=self.revision,reason=reason,window=start)
        if together:self.last_backing=self.at
        self.want_cue=False
        self.force=manual

    def _poll(self):
        if self.ready is not None and self.ready[0].extending:self._extend(*self.ready)
        p=self.pending
        if p is None:return
        early=not p.ticket.done()
        if early and (p.launch is None or not p.launch.available()):return
        self.pending=None
        if p.revision!=self.revision and not p.together:
            if self.cache is not None:self.cache.release()
            self.superseded+=1
            self.log('superseded',reason='continued')
            return
        try:
            if early:
                r=p.launch.first
                p.launch.sent=True
                p.extending=True
            else:r=p.ticket.result()
        except InterruptedError:
            self.superseded+=1
            return
        except ValueError as exc:
            self.deny=self.revision
            self.msg=str(exc)[:195]
            self.log('abstain',reason=self.msg)
            return
        except Exception as exc:
            self.errors+=1
            self.msg='这轮已保持静音。'+str(exc)[:140]
            self.deny=self.revision
            self.log('fault',error=type(exc).__name__,reason=self.msg)
            return
        if p.together and not self._can_back(r):
            if p.launch:p.launch.closed=True
            self.log('abstain',reason='unstable backing')
            return
        if p.launch:
            factor=p.launch.factor(p.launch.now())
            if factor is not None:self.speed=.62*self.speed+.38*factor
            self.log('ready',estimate=p.launch.estimate,lead=early)
        self.ready=(p,r)
        self.reused+=int(r.analysis.get('reused_frames',0))
        self.msg=''

    def _extend(self,p,r):
        if not p.ticket.done():return
        p.extending=False
        try:full=p.ticket.result()
        except Exception as exc:
            p.incomplete=True
            self.errors+=1
            self.log('unfinished',reason=type(exc).__name__)
            return
        # Publish a single immutable stereo or mono buffer pointer. Leave
        # at least 75 ms beyond the latest callback before any difference.
        slot=self.slot
        seam=p.launch.seam
        if slot and slot.start is not None and slot.cursor+round(.075*self.sr)>seam:
            p.incomplete=True
            self.log('unfinished',reason='overlap expired')
            return
        if slot:slot.samples=full.reply
        r.reply=full.reply;r.routes=full.routes
        r.milliseconds.update(full.milliseconds)
        self.extended+=1
        self.log('extended',sample_index=seam,cursor=slot.cursor if slot else 0)

    def _can_back(self,result):
        a=result.plan.intent
        # Only a reasonably stable and continuing groove invites overlap.
        if a.feel.reliable<.57 or len(result.events)<6:return False
        if (self.at-self.last_active)>.18*self.sr:return False
        if len(self.marks)>2 and (self.at-self.marks[-1])>1.4*a.pulse*self.sr:return False
        return a.strummed or a.pedal is not None or a.key.confidence>=.47

    def _schedule(self,f):
        p,r=self.ready
        if p.together and not self._can_back(r):
            self.ready=None;self.log('abstain',reason='player paused')
            return
        since=(self.at-self.last_strike)/self.sr
        quiet=(self.at-self.last_active)/self.sr
        floor=max(self.peak*.115,f.gate*.90)
        fast=self.controls.pacing=='quick'
        ring_age=max(1.85,2.34*r.plan.beat) if not fast else 1.24
        if len(r.events)<=3 and r.events[-1].t-r.events[0].t<.45 and not fast:ring_age=max(2.12,ring_age)
        ringing=(since>=ring_age and f.tail<max(f.gate*1.35,self.peak*.34))
        trace_quiet=(self.at-self.last_trace)/self.sr
        if not p.manual and not p.together and not ringing and (
                quiet<.138 or trace_quiet<(.105 if fast else .182)):return
        now=max(self.at,self.deck.now)
        anchor=(now-p.start)/self.sr
        # Retain silence already captured. If the worker lost a whole beat,
        # find a new musically plausible opening on the same pulse.
        if p.manual:
            hand=decide(r.events,r.plan.intent,len(r.audio)/self.sr,ready=anchor,manual=True)
        else:
            hand=decide(r.events,r.plan.intent,len(r.audio)/self.sr,self.controls.pacing,
                        ready=anchor,heard_until=(max(self.last_active,self.last_trace)-p.start)/self.sr)
        r.handoff=hand
        due=max(now,p.start+round(hand.requested*self.sr))
        if not p.manual and not p.together and not ringing:
            due=max(due,self.last_active+round(.15*self.sr))
        # Callback-level final veto. The worker also checks spectral novelties
        # across host blocks and can disarm the slot before this gate.
        if ringing or p.manual:
            threshold=max(f.gate*1.6,f.tail*2.34,self.peak*.29)
        else:threshold=max(f.gate*1.26,min(floor,self.peak*.06),f.tail*1.9)
        self.peak_guard=threshold
        self.slot=Slot(r.reply,due,float(threshold),p.together)
        self.deck.bind(self.slot)
        self.log('arm',due=due,revision=self.revision,protect=p.start+round(hand.guard*self.sr))
        self.status='armed'
        self.arming=0

    def _first(self):
        slot=self.slot
        p,r=self.ready
        if p.launch:p.launch.accepted=True
        self.audible=True;self.arming=0;self.interrupt=None
        self.overlay=None
        self.status='accompanying' if p.together else 'responding'
        # Include the real decay to the point where it falls below the gate,
        # not the short speculative scratch recording made during the rest.
        end=min(slot.start,max(p.end,max(self.last_active,self.last_trace)+round(.062*self.sr)))
        if end>p.end and self.inputs.low<=p.start:
            r.audio=self.inputs.read(p.start,end)
        r.gap=max(0.,(slot.start-p.start-len(r.audio))/self.sr)
        r.prepared_during_rest=slot.start>p.end and not p.manual
        r.stop_reason=p.reason
        delay=slot.start-slot.due
        r.live=dict(start=slot.start,due=slot.due,recording_start=p.start,
                analysis_end=p.end,late_samples=delay,interrupted=False,
                input_clock=self.sr,actual_device_output='session tape when enabled')
        r.milliseconds.update(entry_late=1000*delay/self.sr,
                   after_last_attack=1000*((slot.start-p.start)/self.sr-r.events[-1].t),
                   after_release=1000*((slot.start-p.start)/self.sr-r.handoff.release))
        self.log('start',start=slot.start,delay=delay,together=p.together)
        # Start listening for the next player turn immediately.
        self.release=max(self.activity.minimum*1.2,self.activity.peak*.057,self.recent_tail*1.85)
        self._reset_phrase()

    def _finish(self):
        slot=self.slot;p,r=self.ready
        if p.launch:p.launch.closed=True
        if slot.start is None:
            self.vetoes+=1
            self.log('veto',reason=slot.cancelled)
            self.ready=None
            if self.revision==p.revision:
                self.revision+=1
                self.last_strike=self.at
                self.last_active=self.at
        else:
            early_end=p.extending or p.incomplete
            cut=slot.cursor<len(slot.samples) or early_end
            n=slot.cursor
            if cut:
                r.reply=r.reply[:n].copy()
                if slot.fade is not None:
                    left=slot.fade
                    r.reply[left:]*=1.-np.arange(1,n-left+1,dtype='f')/self.deck.fade
                r.played=min(len(r.routes),sum(g.t*self.sr<n for g in r.plan.gestures))
                if early_end and not slot.cancelled:
                    self.shortened+=1
                    slot.cancel('late extension')
                    self.msg='计算超时，这次只弹出了开头。'
                else:self.yields+=1
            if p.launch:
                r.live['pickup_clock']=p.launch.report()
                r.live['unextended']=bool(early_end)
                if p.launch.first_ms is not None:r.milliseconds['first_buffer']=p.launch.first_ms
            r.live.update(end=slot.finish,interrupted=cut,reason=slot.cancelled,
                          played_frames=n)
            if self.interrupt is not None:
                r.live['pickup']=self.interrupt
                r.milliseconds['yield']=(slot.finish-self.interrupt)*1000/self.sr
            if n>0:
                self.context=r.commit(self.context)
                self.turns+=1;self.last_result=r
                self.timing=dict(r.milliseconds)
                self.on_result(r)
            self.log('finish',end=slot.finish,cut=cut,heard=n)
        self.ready=None
        self.slot=None;self.deck.slot=None
        self.audible=False;self.give_way=False;self.arming=0
        self.status='playing' if self.begin is not None else 'listening'

    def _listen(self,f,mic,overlap):
        h=self.hop
        slot=self.slot
        sustain=overlap and slot is not None and not slot.accompaniment
        if sustain and self.begin is None:
            # A fading tail from the previous turn is not a barge-in.
            if f.level<self.release*.56:self.release=max(f.gate*1.12,self.release*.75)
            threshold=max(f.gate*1.08,self.release)
            if f.leaked:self.arming=0
            elif f.level>=threshold and (f.strike or f.rise>1.4 or self.arming>0 or f.tail<f.gate):
                self.arming+=1
            else:self.arming=max(0,self.arming-1)
            need=4 if self.controls.monitor=='speakers' else 2
            if self.arming>=need:
                at=self.at-self.arming*h
                self._begin_phrase(at)
                self.interrupt=at
                slot.cancel('player')
                self.log('yield',pickup=at)
            else:return
        elif self.begin is None:
            if self.activity.count<2:return
            self._begin_phrase(self.at-2*h)
        self.peak=max(self.peak*.997,f.level)
        if np.max(abs(mic),initial=0.)>=.998:self.clip=True
        if f.level>=max(f.gate*.9,self.peak*.105):self.last_active=self.at
        if f.tail>self.quiet_floor or f.level>1.41*self.quiet_floor:self.last_trace=self.at
        waiting=(self.pending and not self.pending.together or self.ready and not self.ready[0].together)
        fresh=f.strike or (bool(waiting) and f.active and f.rise>1.35 and f.flux>.30)
        if fresh and self.at-self.last_strike>=.059*self.sr:
            self.last_strike=self.at-h
            self.marks.append(self.last_strike)
            self._invalidate('onset')

    def _consider(self,f):
        if self.begin is None:
            if self.want_cue:self.want_cue=False
            return
        length=(self.at-self.begin)/self.sr
        quiet=(self.at-self.last_active)/self.sr
        age=(self.at-self.last_strike)/self.sr
        if self.deny==self.revision and quiet>.47:
            self._reset_phrase()
            return
        if self.want_cue and self.ready and not self.slot:
            p,r=self.ready;p.manual=True;p.together=False;p.reason='cue'
            self.want_cue=False
        if self.slot or self.pending:return
        if self.ready:
            self._schedule(f)
            return
        if length<.145:return
        if self.want_cue:
            self._ticket(True,False,'cue')
            return
        if self.controls.pacing=='manual' or self.deny==self.revision:return
        if self.at-self.last_plan<.106*self.sr:return
        if quiet>=.084 and age>=.143 and self.at-self.last_trace>=.05*self.sr:
            self._ticket(False,False,'pause')
        elif age>=.78 and f.tail<max(.58*self.peak,1.31*f.gate):
            self._ticket(False,False,'ring')

    def process(self,start,mic,out):
        # No discarded tail at an internal 10 ms boundary. On host overflow,
        # clear stale plans and re-arm at the new device time.
        if start!=self.inputs.now:
            if self.band:self.band.reset()
            self.gap_count+=1;self.log('clock_gap',at=start)
            if self.slot:self.slot.cancel('clock gap')
            if not self.slot:self.ready=None
            self._reset_phrase()
            self.at=start
            self.inputs.reset(start);self.outputs.reset(start);self.activity.leakage.reset()
        if self.tape:self.tape.push(mic,out)
        self.inputs.push(mic);self.outputs.push(out)
        self._poll()
        if self.prefetch and not self.band:self._prefix()
        while self.at+self.hop<=self.inputs.now:
            i=self.at;self.at+=self.hop
            current=self.inputs.read(i,self.at);reference=self.outputs.read(i,self.at)
            started=self.slot and self.slot.start is not None and self.slot.start<self.at
            if started and not self.audible:self._first()
            f=self.activity.sample(current,reference,self.at,self.begin is None)
            self.meters.append((f.level,float(np.sqrt((reference@reference)/self.hop))))
            self.recent_tail=f.tail
            self.level=max(-96.,20*math.log10(max(.00001,f.level)),self.level-1.65)
            if self.band:
                self.band.listen(f,self.inputs)
                self.clip=bool(np.max(np.abs(current),initial=0.)>=.998)
                continue
            if self.audible and self.give_way:
                self.slot.cancel('cue');self.give_way=False
            self._listen(f,current,self.audible)
            if self.slot and self.slot.finish is not None and self.slot.finish<=self.at:
                self._finish()
            if not self.audible:self._consider(f)
        if self.band:self.status='accompanying' if self.band.was_playing else 'listening'
        elif self.slot and self.audible:self.status='accompanying' if self.slot.accompaniment else 'responding'
        elif self.slot:self.status='armed'
        elif self.pending:self.status='thinking'
        elif self.ready:self.status='waiting'
        elif self.begin is not None:self.status='playing'
        else:self.status='listening'
        self.deck.ack=self.inputs.now

    def picture(self):
        """A display-only copy, never computed in the sound card callback."""
        levels=np.asarray(tuple(self.meters),dtype='f')
        graph=np.rint(np.sqrt(np.minimum(1.,levels))*400.).astype('i').tolist()
        data=dict(clock_s=round(self.at/self.sr,3),levels=graph,events=[],elapsed=0.)
        slot=self.slot
        ready=self.ready
        if slot is not None and ready is not None and slot.start is not None and self.audible:
            played=slot.cursor/self.sr
            r=ready[1]
            near=[g for g in r.plan.gestures if played-.92<g.t<played+.35]
            data.update(events=[g.public(False) for g in near],elapsed=played,
                        key=r.plan.key,bpm=round(60/r.plan.beat),role=r.plan.intent.role)
        return data

    def summary(self):
        d=self.deck.drums
        clock=None
        if d and d.config.enabled:
            clock=dict(style=d.config.style,bpm=d.config.bpm,volume=d.volume,
                       beat=int(self.deck.now/d.step)%d.config.beats+1,beats=d.config.beats)
        return dict(status=self.status,level=round(self.level,1),turns=self.turns,
                    band=self.band.describe() if self.band else None,drums=clock,
                    count=self.context.count,submitted=self.submitted,errors=self.errors,
                    snapshots=self.prefix_count,reused_frames=self.reused,
                    extended=self.extended,shortened=self.shortened,
                    withdrawn=self.superseded,vetoes=self.vetoes,yields=self.yields,
                    drops=self.deck.dropped,xruns=self.deck.xruns,clock_gaps=self.gap_count,
                    speaker_matches=self.activity.leakage.matches,clipped=bool(self.clip),
                    tape_seconds=round(self.tape.duration,2) if self.tape else 0.,
                    truncated=bool(self.tape and self.tape.truncated),message=self.msg,
                    rate=self.sr,timings={k:round(float(v),2) for k,v in self.timing.items()},
                    marks=[round((v-self.at)/self.sr,3) for v in tuple(self.marks)[-12:]],
                    waiting_ms=(max(0,round(1000*(self.slot.due-self.deck.now)/self.sr))
                                if self.slot and self.slot.start is None else None))
