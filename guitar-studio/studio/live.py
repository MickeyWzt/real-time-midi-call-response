"""Direct full-duplex guitar. Device enumeration and format checks never start a stream."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import math
import queue
import threading
import time

import numpy as np

from .compose import MODES
from .detect import ear, contact
from scipy.special import expit
from .engine import respond, warmup
from .features import SR, HOP, change_rate, features, spectrum
from .listen import scan, rms, analyze
from .rolling import PhraseCache

LIMIT = 18.0
HOST = ('Windows WASAPI','ASIO','Core Audio','ALSA','MME','Windows DirectSound')


def devices():
    import sounddevice as sd
    apis=sd.query_hostapis()
    rows=[]
    for i,item in enumerate(sd.query_devices()):
        host=apis[item['hostapi']]['name']
        for kind in ('input','output'):
            n=item['max_'+kind+'_channels']
            if n<=0:
                continue
            options=[]
            for sr in (48000,44100):
                f=sd.check_input_settings if kind=='input' else sd.check_output_settings
                try:
                    f(device=i,samplerate=sr,channels=min(n,2),dtype='float32')
                    options.append(sr)
                except (sd.PortAudioError,ValueError):
                    pass
            if options:
                rows.append(dict(index=i,kind=kind,host=host,name=item['name'],rates=options,
                                 channels=min(2,n),latency_ms=round(item['default_low_'+kind+'_latency']*1000,1)))
    return sorted(rows,key=lambda d:(HOST.index(d['host']) if d['host'] in HOST else 9,d['index']))


def choose(devs, input_id, output_id):
    def selected(idx,kind):
        for d in devs:
            if d['index']==idx and d['kind']==kind:
                return d
        raise ValueError('找不到所选音频设备，请检查接线并刷新。')
    src,dst=selected(input_id,'input'), selected(output_id,'output')
    if src['host']!=dst['host']:
        raise ValueError('输入和输出须使用同一种音频接口，例如都选 WASAPI。')
    rates=[s for s in src['rates'] if s in dst['rates']]
    if not rates:
        raise ValueError('输入与输出没有共同的采样率，请检查设备设置。')
    return rates[0],src['channels'],dst['channels']


@dataclass
class Turn:
    audio: np.ndarray
    prior: np.ndarray
    firsts: list
    quiet: float
    reason: str
    sequence: int = 0

    def key(self,sr):
        return self.sequence,len(self.audio)-round(self.quiet*sr)


class StreamAnalysis:
    """Fast feedback for the player and a separate context-rich pass for the reply."""
    def __init__(self,sr,gate):
        self.sr=sr
        self.gate=gate
        self.features=np.empty((0,15),'f')
        self.logged=[]
        self.confirmed=[]
        self.indicated=0
        self.firsts=[]
        self.hop=sr//100

    def push(self,pcm,final=False):
        # Anchor the rolling FFT/resampler at exact 10 ms boundaries. A frame
        # sees 180 ms of convolutions, 100 ms of normalization, and 40 ms FFT.
        total=len(pcm)//self.hop
        stop=total if final else max(0,total-ear().lookahead_ms//10)
        early=max(0,total-contact().lookahead_ms//10)
        done=len(self.features)
        if stop<=done and (final or early<=self.indicated):
            return
        # The FFT, normalization and resampled audio are shared by both passes.
        begin=max(0,done-40)
        segment=pcm[begin*self.hop:total*self.hop]
        y=change_rate(segment,self.sr,SR)
        data=features(spectrum(y,SR))
        if stop>done:
            prob=expit(ear().logits(data))
            self.features=np.concatenate([self.features,prob[done-begin:stop-begin]])
            if not final:
                for a in scan(y,prob[:stop-begin],self.gate):
                    frame=a.frame+begin
                    if frame>=stop-1 or frame<done-1 or self.confirmed and frame-self.confirmed[-1]<7:
                        continue
                    self.confirmed.append(frame)
        # Early direction and texture are provisional. Never send these scores
        # to the full gesture/voice planner, or use them to trigger a turn.
        if final or early<=self.indicated:
            return
        preview=expit(contact().logits(data))
        for a in scan(y,preview[:early-begin],self.gate):
            frame=a.frame+begin
            if (frame>=early-1 or frame<self.indicated-1 or
                    self.logged and frame-self.logged[-1]<7):
                continue
            self.logged.append(frame)
            self.firsts.append(dict(frame=frame,heard_s=round(total*.01,4),
                                    estimated_contact_s=round(begin*.01+a.t,4),
                                    kind='扫弦' if a.prob[1]>.5 else '单音',
                                    direction=('上' if a.prob[2]>.5 else '下') if a.prob[1]>.5 else None))
        self.indicated=early


class PhraseGate:
    """Turn detector in exact 10 ms frames, deterministic under arbitrary host blocks."""
    def __init__(self,sr=48000,gate_db=-48.,pause_ms=260):
        if sr not in (44100,48000):
            raise ValueError('现场设备需要支持 44.1 或 48 kHz。')
        if not -75.<=gate_db<=-22. or not 180<=pause_ms<=1100:
            raise ValueError('请检查启动电平与停顿时间。')
        self.sr=sr
        self.hop=sr//100
        self.gate_db=float(gate_db)
        self.amplitude=10.**(gate_db/20.)
        self.pause=int(round(pause_ms/10))
        self.recording=np.empty(round((LIMIT+.5)*sr),'f')
        self.sequence=0
        self.reset()

    def reset(self):
        self.sequence+=1
        self.history=deque(maxlen=11)
        self.live=False
        self.used=0
        self.above=0
        self.since=0
        self.peak=0.
        self.last_attack=0
        self.analyzer=StreamAnalysis(self.sr,self.gate_db-5.)
        self.carry=np.empty(0,'f')

    def _append(self,frame):
        self.recording[self.used:self.used+self.hop]=frame
        self.used+=self.hop

    def finish(self,reason='manual'):
        if not self.live or self.used<.115*self.sr:
            return None
        x=self.recording[:self.used].copy()
        self.analyzer.push(x,final=True)
        pending=Turn(x,self.analyzer.features,self.analyzer.firsts,self.since*.01,reason,self.sequence)
        self.reset()
        return pending

    def provisional(self):
        # A speculative take is private to the worker. It is valid only until
        # the next audible frame and never starts playback by itself.
        if not self.live or self.since<9 or not self.analyzer.confirmed:
            return None
        stop=self.used-(self.since-9)*self.hop
        if stop<.16*self.sr or self.last_attack*self.hop>stop-.075*self.sr:
            return None
        count=max(0,stop//self.hop-ear().lookahead_ms//10)
        return Turn(self.recording[:stop].copy(),self.analyzer.features[:count].copy(),
                    self.analyzer.firsts.copy(),.09,'preparation',self.sequence)

    def _sample(self,frame):
        level=rms(frame)
        if not self.live:
            self.history.append(frame.copy())
            self.above=self.above+1 if level>=self.amplitude else 0
            if self.above<2:
                return None
            self.live=True
            for f in self.history:
                self._append(f)
            self.history.clear()
        else:
            self._append(frame)
        current=self.used//self.hop
        self.peak=max(level,self.peak*.996)
        self.since = self.since+1 if level<max(self.amplitude*.84,self.peak*.118) else 0
        if current>=8 and current%2==0:
            self.analyzer.push(self.recording[:self.used])
        marks=self.analyzer.confirmed
        last=marks[-1] if marks else 0
        self.last_attack=last
        wait=self.pause
        if len(marks)>=3:
            interval=float(np.median(np.diff(marks[-7:])))
            # Short muted strokes still belong to one phrase when played in time.
            wait=max(wait,min(85,int(round(interval*1.19))-(current-last-self.since)))
        if current>=LIMIT*100:
            return self.finish('limit')
        if self.since>=wait and current-last>=14:
            return self.finish('pause')
        # Ring-out is allowed to continue softly under the response. A slowly
        # moving or sustained note is never cut merely because 330 ms elapsed.
        if last and current-last>max(152,2*self.pause+40) and level<self.peak*.44:
            return self.finish('ring')
        return None

    def feed(self,audio):
        pcm=np.asarray(audio,dtype='f').reshape(-1)
        if len(self.carry):
            pcm=np.concatenate((self.carry,pcm))
        done=len(pcm)//self.hop*self.hop
        for j in range(0,done,self.hop):
            turn=self._sample(pcm[j:j+self.hop])
            if turn is not None:
                return turn
        self.carry=pcm[done:].copy()
        return None


def prepare_prefix(pcm,sr,prior,gate_db,previous):
    """Speculative measurement only. No decisions, rendering or playback."""
    cache=PhraseCache(previous)
    analyze(pcm,sr,gate_db=gate_db-5.,prior=prior,cache=cache)
    return cache.release()


def answer_turn(turn,sr,mode='answer',seed=0,gate_db=-48,prefix=None):
    prior=turn.prior
    if len(prior)<len(turn.audio)//(sr//100):
        analysis=StreamAnalysis(sr,gate_db-5.)
        analysis.features=prior
        analysis.push(turn.audio,final=True)
        prior=analysis.features
    cache=PhraseCache(prefix) if prefix is not None else None
    result=respond(turn.audio,sr,mode,seed,gate_db=gate_db-5.,prior=prior,
                   name='现场吉他',gap=0.,cache=cache)
    if cache is not None:
        result.analysis_reuse=dict(feature_frames=cache.prefix_frames,
                                   voicings=cache.tone_hits,curves=cache.curve_hits)
    result.milliseconds.update(quiet_before_response=turn.quiet*1000)
    result.stop_reason=turn.reason
    result.analysis_frames=len(turn.audio)
    return result


class PendingReply:
    """Render during the player's rest and discard the work if the player continues."""
    def __init__(self,pool,sr,mode,gate_db):
        self.pool=pool
        self.sr=sr
        self.mode=mode
        self.gate_db=gate_db
        self.job=None
        self.key=None
        self.prefix=None
        self.probe=None
        self.next_probe=100
        self.sequence=None

    def _collect(self):
        if self.probe is not None and self.probe.done():
            if not self.probe.cancelled() and self.probe.exception() is None:
                self.prefix=self.probe.result()
            self.probe=None

    def _forget(self):
        if self.probe is not None:
            self.probe.cancel()
        self.probe=self.prefix=None
        self.next_probe=100

    def prepare(self,detector,seed):
        if not detector.live:
            return
        if self.sequence!=detector.sequence:
            self._forget()
            self.sequence=detector.sequence
        self._collect()
        key=(detector.sequence,detector.used-detector.since*detector.hop)
        if self.job and not self.job.done():
            return
        n=detector.used//detector.hop
        if detector.since==0 and n>=self.next_probe and self.probe is None and detector.last_attack:
            # The executor sees a snapshot, never the live recording buffer.
            self.next_probe=n+68
            self.probe=self.pool.submit(prepare_prefix,detector.recording[:detector.used].copy(),
                                        self.sr,detector.analyzer.features.copy(),self.gate_db,self.prefix)
        if detector.since<9 or self.key==key:
            return
        turn=detector.provisional()
        if turn is None:
            return
        self.key=turn.key(self.sr)
        self.job=self.pool.submit(answer_turn,turn,self.sr,self.mode,seed,self.gate_db,self.prefix)

    def finish(self,turn,seed):
        start=time.perf_counter()
        self._collect()
        prefix=self.prefix if turn.sequence==self.sequence else None
        self._forget()
        job,key=self.job,self.key
        self.job=self.key=None
        result=None
        if job is not None:
            # Require the very same phrase and uninterrupted quiet, including
            # a last look for weak attacks just below the energy threshold.
            same=turn.key(self.sr)==key and turn.reason=='pause'
            tail=turn.prior[key[1]//(self.sr//100)+3:,0]
            if same and tail.max(initial=0.)<.43:
                try:
                    result=job.result()
                except ValueError:
                    pass  # A truncated last attack can require the full release.
            else:
                job.cancel()
        if result is None:
            result=answer_turn(turn,self.sr,self.mode,seed,self.gate_db,prefix)
        else:
            result.audio=turn.audio
            result.stop_reason=turn.reason
            result.prepared_during_rest=True
        result.milliseconds.update(quiet_before_response=turn.quiet*1000,
                                   after_gate=(time.perf_counter()-start)*1000)
        return result


class Live:
    """The callback copies audio only. Inference runs on a separate worker."""
    def __init__(self):
        self.stream=None
        self.thread=None
        self.guard=threading.RLock()
        self.reset_state()

    def reset_state(self):
        self.end=threading.Event()
        self.manual=threading.Event()
        self.events=queue.Queue(maxsize=90)
        self.output=None
        self.cursor=0
        self.suppress=0
        self.takes=0
        self.dropped=0
        self.xruns=0
        self.level=-100.
        self.status='idle'
        self.msg=''
        self.rate=48000
        self.marks=[]
        self.timings={}
        self.channel=0
        self.gain=1.
        self.previous_gain=None
        self.clipped=False
        self.mode='answer'
        self.latencies=None
        self.last_close=None

    def start(self,settings,on_result):
        import sounddevice as sd
        with self.guard:
            if self.stream is not None:
                raise ValueError('当前已有一轮现场接句，请先停止。')
            self.reset_state()
            inputs=int(settings['input'])
            outputs=int(settings['output'])
            self.rate,ins,outs=choose(devices(),inputs,outputs)
            self.channel=int(settings.get('channel',0))
            if self.channel<0 or self.channel>=ins:
                raise ValueError('输入通道不可用。')
            self.mode=settings.get('mode','answer')
            if self.mode not in MODES:
                raise ValueError('接句方式无效。')
            self.gain=float(settings.get('gain',.48))
            if not 0.<=self.gain<=1.:
                raise ValueError('回应音量无效。')
            self.detector=PhraseGate(self.rate,float(settings.get('gate',-48)),int(settings.get('pause',260)))
            self.on_result=on_result
            warmup()
            try:
                self.stream=sd.Stream(device=(inputs,outputs),samplerate=self.rate,channels=(ins,outs),
                                      blocksize=0,dtype='float32',latency='low',callback=self._callback)
                self.stream.start()
                self.latencies=[round(t*1000,2) for t in self.stream.latency]
                self.status='listening'
                self.thread=threading.Thread(target=self._worker,daemon=True,name='guitar-live-worker')
                self.thread.start()
            except Exception:
                self.stop()
                raise

    def set_gain(self,value):
        gain=float(value)
        if not 0.<=gain<=1.:
            raise ValueError('回应音量无效。')
        self.gain=gain
        return dict(gain=self.gain)

    def _callback(self,indata,outdata,frames,clock,flags):
        outdata.fill(0.)
        if flags:
            self.xruns+=1
        if self.end.is_set():
            return
        clip=self.output
        if clip is not None:
            n=min(frames,len(clip)-self.cursor)
            gain=self.gain
            section=clip[self.cursor:self.cursor+n,None]
            if self.previous_gain is None or self.previous_gain==gain:
                outdata[:n]=section*gain
            else:
                outdata[:n]=section*np.linspace(self.previous_gain,gain,n,dtype='f')[:,None]
            self.previous_gain=gain
            self.cursor+=n
            if self.cursor>=len(clip):
                self.suppress=round(.16*self.rate)
                self.output=None
                self.previous_gain=None
                self.status='settling'
            return
        if self.suppress>0:
            self.suppress-=frames
            return
        if self.status=='settling':
            self.status='listening'
        if self.status in ('thinking','idle','error'):
            return
        try:
            self.events.put_nowait(indata[:,self.channel].copy())
        except queue.Full:
            self.dropped+=1

    def _worker(self):
        try:
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix="guitar-render") as pool:
                self._work(PendingReply(pool,self.rate,self.mode,self.detector.gate_db))
        except Exception as exc:
            self.msg='现场音频已暂停。'+str(exc)[:170]
            self.status='error'

    def _work(self,pending):
        while not self.end.is_set():
            try:
                frame=self.events.get(timeout=.12)
            except queue.Empty:
                continue
            if self.status not in ('listening','playing'):
                continue
            self.level=max(-96.,20*math.log10(max(1.e-6,rms(frame))),self.level-3.4)
            if len(frame) and abs(frame).max()>=.997:
                self.clipped=True
            turn=self.detector.feed(frame)
            if self.manual.is_set():
                self.manual.clear()
                if turn is None:
                    turn=self.detector.finish()
            if turn is None:
                pending.prepare(self.detector,self.takes)
                self.status='playing' if self.detector.live else 'listening'
                self.marks=self.detector.analyzer.firsts[-12:]
                continue
            self.last_close=time.perf_counter()
            self.status='thinking'
            self.marks=turn.firsts[-12:]
            try:
                result=pending.finish(turn,self.takes)
            except ValueError as exc:
                self.msg=str(exc)
                self.status='listening'
                continue
            if self.end.is_set():
                break
            self.takes+=1
            self.msg=''
            self.level=-96.
            self.timings=result.describe(False)['ms']
            self.on_result(result)
            self.cursor=0
            self.status='responding'
            self.output=result.reply

    def turn_now(self):
        if self.stream is not None and self.status=='playing':
            self.manual.set()

    def snapshot(self):
        if self.stream is not None and not self.stream.active and not self.end.is_set():
            self.status='error'
            self.msg='音频设备已断开，请停止并刷新声卡。'
        return dict(state=self.status,level=round(self.level,1),clipped=self.clipped,takes=self.takes,
                    warnings=self.xruns,dropped=self.dropped,marks=self.marks,message=self.msg,
                    sr=self.rate,driver_ms=self.latencies,timing=self.timings)

    def stop(self):
        with self.guard:
            self.end.set()
            if self.stream is not None:
                try:
                    self.stream.abort()
                finally:
                    self.stream.close()
                    self.stream=None
            if self.thread is not None:
                self.thread.join(timeout=4.)
                self.thread=None
            self.status='idle'
            self.output=None
            self.level=-96.
            self.marks=[]
            if hasattr(self,'detector'):
                self.detector.reset()
                self.detector.recording.fill(0)
            self.events=queue.Queue(maxsize=90)
