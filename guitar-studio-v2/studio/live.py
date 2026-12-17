"""Explicit, local, full-duplex guitar input. No device opened at import."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import queue,secrets,threading,time
import numpy as np
import soundfile as sf

from .engine import warmup,TAKES,as_json
from .transport import Deck
from .exchange import Exchange,Controls
from .drums import Drums,Rhythm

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
                    f(device=i,samplerate=sr,channels=min(n,8 if kind=='input' else 2),dtype='float32')
                    options.append(sr)
                except (sd.PortAudioError,ValueError):
                    pass
            if options:
                rows.append(dict(index=i,kind=kind,host=host,name=item['name'],rates=options,
                                 channels=min(8 if kind=='input' else 2,n),
                                 latency_ms=round(item['default_low_'+kind+'_latency']*1000,1)))
    return sorted(rows,key=lambda d:(HOST.index(d['host']) if d['host'] in HOST else 9,d['index']))


def choose(devs, input_id, output_id):
    def selected(idx,kind):
        for d in devs:
            if d['index']==idx and d['kind']==kind:
                return d
        raise ValueError('找不到所选音频设备，请检查接线并刷新。')
    src,dst=selected(input_id,'input'), selected(output_id,'output')
    if src['host']!=dst['host']:
        raise ValueError('输入和输出须使用同一种音频接口，例如 Core Audio 或 WASAPI。')
    rates=[s for s in src['rates'] if s in dst['rates']]
    if not rates:
        raise ValueError('输入与输出没有共同的采样率，请检查设备设置。')
    return rates[0],src['channels'],dst['channels']


class Live:
    def __init__(self):
        self.stream=None
        self.thread=None
        self.lock=threading.RLock()
        self.end=threading.Event()
        self.worker=None
        self.pool=None
        self.failure=''
        self.deck=None
        self.latencies=None
        self.saved=None
        self.cue=threading.Event()
        self.stop_version=0

    def start(self,settings,on_result,context=None,reference=None,*,book=None):
        import sounddevice as sd
        controls=Controls(mode=settings.get('mode','answer'),tone=settings.get('tone','auto'),
            pacing=settings.get('pacing','natural'),gate=float(settings.get('gate',-48.)),
            policy=settings.get('policy','dialogue'),monitor=settings.get('monitor','headphones'),
            record=settings.get('record') is True)
        src,dst=int(settings['input']),int(settings['output'])
        token=self.stop_version
        sr,ins,outs=choose(devices(),src,dst)
        channel=int(settings.get('channel',0))
        gain=float(settings.get('gain',.52))
        rhythm=Rhythm.parse(settings.get('drums',{}))
        if not (0<=channel<ins):raise ValueError('输入通道不可用。')
        if not 0.<=gain<=1.:raise ValueError('回应音量无效。')
        warmup()
        with self.lock:
            if token!=self.stop_version:raise ValueError('已取消启动。')
            if self.stream is not None:raise ValueError('请先结束正在进行的演奏。')
            self.failure='';self.cue.clear();self.end.clear()
            deck=Deck(sr,channel,gain)
            if rhythm.enabled or controls.policy=='together':deck.drums=Drums(rhythm,sr)
            pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='guitar-phrase')
            try:
                worker=Exchange(deck,controls,pool,on_result,context=context,reference=reference,book=book)
                stream=sd.Stream(device=(src,dst),samplerate=sr,channels=(ins,outs),
                    blocksize=0,dtype='float32',latency='low',callback=deck.callback)
                self.stream=stream
                stream.start()
                self.latencies=[round(t*1000,2) for t in stream.latency]
                self.worker=worker;self.deck=deck;self.pool=pool;self.saved=None
                self.thread=threading.Thread(target=self._work,args=(worker,deck),
                            daemon=True,name='guitar-playback')
                self.thread.start()
            except Exception:
                deck.closed=True
                pool.shutdown(wait=False,cancel_futures=True)
                if self.stream is not None:
                    try:self.stream.close()
                    finally:self.stream=None
                raise

    def _work(self,worker,deck):
        last=time.monotonic()
        try:
            while not self.end.is_set() and not deck.closed:
                try:packet=deck.events.get(timeout=.16)
                except queue.Empty:
                    if time.monotonic()-last>2.4:
                        raise RuntimeError('音频接口没有继续送入采样，请检查连接。')
                    continue
                last=time.monotonic()
                if self.cue.is_set():
                    worker.cue();self.cue.clear()
                worker.process(*packet)
        except Exception as exc:
            deck.closed=True
            self.failure=str(exc)[:210] or type(exc).__name__
            self.end.set()

    def set_gain(self,value):
        level=float(value)
        if not 0.<=level<=1.:raise ValueError('回应音量无效。')
        if self.deck:self.deck.gain=level
        return dict(gain=level)

    def drum_level(self,value):
        level=float(value)
        if not 0.<=level<=1.:raise ValueError('鼓机音量无效。')
        if self.deck and self.deck.drums:self.deck.drums.volume=level
        return dict(volume=level)

    def turn_now(self):
        if not self.stream or self.end.is_set():raise ValueError('请先打开现场演奏。')
        self.cue.set()

    def snapshot(self):
        with self.lock:
            active=self.stream is not None and not self.end.is_set()
            info=self.worker.summary() if self.worker else dict(status='idle',level=-96.,turns=0,
                    message='',marks=[],clip=False,tape_seconds=0.,count=0,timings={})
            if not active:info['status']='error' if self.failure else 'idle'
            if active and self.worker:info['display']=self.worker.picture()
            if self.failure:info['message']=self.failure
            info.update(active=active,connected=self.stream is not None,latencies=self.latencies,
                recorded=bool(self.worker and self.worker.tape and self.worker.tape.written),
                gain=self.deck.gain if self.deck else .52,saved_session=str(self.saved or ''))
            return info

    def stop(self):
        with self.lock:
            session=self.stream is not None
            self.stop_version+=1
            self.end.set()
            if self.deck:self.deck.closed=True
            if self.stream is not None:
                try:self.stream.abort()
                except Exception:pass
                try:self.stream.close()
                except Exception as exc:self.failure=str(exc)[:160]
                self.stream=None
            if self.thread is not None and self.thread is not threading.current_thread():
                self.thread.join(timeout=2.0)
            if session and self.worker and (not self.thread or not self.thread.is_alive()):
                self.worker.finish_capture()
            self.thread=None
            if self.pool is not None:
                self.pool.shutdown(wait=False,cancel_futures=True)
            self.pool=None

    def replay(self):
        from .engine import wav
        with self.lock:
            if self.stream is not None or not self.worker or not self.worker.tape or not self.worker.tape.written:
                raise ValueError('请先录下整场并停止现场合奏。')
            tape=self.worker.tape
            pieces=[]
            left=self.worker.sr*45
            for pair in reversed(list(tape.chunks())):
                if left<=0:break
                block=pair[-left:]
                pieces.append(np.sum(block.astype('f'),axis=1)/65536.)
                left-=len(block)
            return wav(np.concatenate(pieces[::-1]),self.worker.sr,'PCM_16')

    def save_session(self,folder=TAKES):
        with self.lock:
            if self.stream is not None:raise ValueError('请先结束现场演奏再导出。')
            worker=self.worker
            if not worker or not worker.tape or not worker.tape.written:
                raise ValueError('没有可导出的现场录音。开始前可勾选录下整场。')
            if self.saved:return self.saved
            tape=worker.tape
            path=Path(folder)/(datetime.now().strftime('%Y%m%d-%H%M%S')+'-合奏-'+secrets.token_hex(3))
            path.mkdir(parents=True,exist_ok=False)
            with sf.SoundFile(path/'stems.wav','w',worker.sr,channels=2,subtype='PCM_16') as stems,\
                 sf.SoundFile(path/'session.wav','w',worker.sr,channels=1,subtype='PCM_24') as mix:
                for pair in tape.chunks():
                    stems.write(pair)
                    mix.write(np.sum(pair.astype('f'),axis=1)/65536.)
            log=dict(rate=worker.sr,left='instrument input',right='application output',
                     first_sample=tape.written-round(tape.duration*tape.sr),
                     status=worker.summary(),recent_events=list(worker.records),
                     driver_latency_ms=self.latencies)
            (path/'session.json').write_text(as_json(log,2),encoding='utf8')
            self.saved=path
            return path

    def clear(self):
        with self.lock:
            if self.stream is not None:raise ValueError('请先结束现场演奏。')
            self.worker=None;self.deck=None;self.saved=None;self.failure='';self.latencies=None
