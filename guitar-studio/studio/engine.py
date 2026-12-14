"""Direct local audio-in/audio-out entry point shared by files, live mode and tests."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import re
import secrets
import time

import numpy as np
import soundfile as sf

from .compose import Plan, compose
from .detect import ear, contact, LOOKAHEAD_MS
from .events import Touch
from .features import change_rate, mono
from .listen import analyze
from .phrase_net import musician
from .pitch import masks
from .texture import counter
from .hand import hand
from .brush import brush
from .voice import Voice, active_level
from .recovery import full_scale_fraction, recover_chord

ROOT = Path(__file__).resolve().parents[1]
TAKES = ROOT / 'takes'
MAX_SECONDS = 45
GAP = .34


def warmup():
    masks()
    ear().predict(np.zeros(7200,'f'),12000)
    contact().predict(np.zeros(7200,'f'),12000)
    counter().observe(np.zeros(1200,'f'))
    musician()
    hand()
    brush()


def read_audio(source):
    """Bound duration before decoding. Stereo is preserved through rendering."""
    with sf.SoundFile(source) as file:
        if file.samplerate<12000 or file.samplerate>192000:
            raise ValueError('请使用 12 至 192 kHz 的录音。')
        if file.channels not in (1,2):
            raise ValueError('请选用单声道或立体声录音。')
        if file.frames/file.samplerate>MAX_SECONDS or file.frames<=0:
            raise ValueError(f'请截取不超过 {MAX_SECONDS} 秒的一段吉他录音。')
        data, sr = file.read(dtype='float32'), file.samplerate
    if not np.isfinite(data).all():
        raise ValueError('录音包含无效采样。')
    if sr not in (16000,22050,24000,32000,44100,48000):
        data, sr = change_rate(data,sr,48000),48000
    return data, sr


def join(x,y,sr,gap=GAP):
    pad = np.zeros((round(sr*gap),*x.shape[1:]),'f')
    return np.concatenate([x,pad,y],axis=0)


def wav(data,rate,subtype='PCM_24'):
    f=BytesIO()
    sf.write(f,data,rate,format='WAV',subtype=subtype)
    return f.getvalue()


def file_slug(text):
    val=re.sub(r'[^\w-]+','-',str(text),flags=re.UNICODE).strip('-')[:45]
    return val or 'guitar'


@dataclass
class Result:
    audio: np.ndarray
    rate: int
    events: list[Touch]
    plan: Plan
    reply: np.ndarray
    routes: list
    milliseconds: dict
    name: str
    gap: float = GAP
    prepared_during_rest: bool = False
    analysis_frames: int = 0
    stop_reason: str = "file"
    full_scale: float = 0.
    analysis_reuse: dict | None = None

    @property
    def warning(self):
        if self.full_scale < .002:
            return ''
        tip='录音有明显过载迹象。请降低录音增益，已削掉的波形无法恢复。'
        if self.events[0].articulation=='sustained-chord':
            return '从延音估计出一个和弦，无法确定扫弦方向。'+tip
        return tip

    def track(self,kind):
        if kind=='input':
            return self.audio
        if kind=='reply':
            return self.reply
        if kind=='dialogue':
            return join(self.audio,self.reply,self.rate,self.gap)
        raise ValueError('没有这条音轨。')

    def describe(self,full=True):
        return {
            "name": self.name,"sample_rate":int(self.rate),
            "channels":1 if self.audio.ndim==1 else self.audio.shape[1],
            "input_seconds":round(len(self.audio)/self.rate,5),
            "reply_seconds":round(len(self.reply)/self.rate,5),
            "reply_at":round((len(self.audio)+round(self.rate*self.gap))/self.rate,5),
            "estimated_bpm":round(60/self.plan.beat,1),"estimated_key":self.plan.key,
            "mode":self.plan.mode,"seed":int(self.plan.seed),
            "instrument":"current recording","model_lookahead_ms":LOOKAHEAD_MS,
            "full_scale_fraction":round(self.full_scale,6),"warning":self.warning,
            "live_preview_lookahead_ms":contact().lookahead_ms,
            "analysis_stage":"completed take",
            "analysis_reuse":self.analysis_reuse,
            "stop_reason":self.stop_reason, "prepared_during_rest":self.prepared_during_rest,
            "analysis_seconds":round((self.analysis_frames or len(self.audio))/self.rate,5),
            "call":[g.public(full) for g in self.events],
            "answer":[g.public(full) for g in self.plan.gestures],
            "audio_routes":self.routes,
            "ms":{k:round(float(v),2) for k,v in self.milliseconds.items()},
        }

    def save(self,folder=TAKES):
        stamp=datetime.now().strftime('%Y%m%d-%H%M%S')
        dest=Path(folder)/(stamp+'-'+file_slug(self.name)+'-'+secrets.token_hex(3))
        dest.mkdir(parents=True,exist_ok=False)
        for k in ('input','reply','dialogue'):
            sf.write(dest/(k+'.wav'),self.track(k),self.rate,subtype='PCM_24')
        (dest/'performance.json').write_text(json.dumps(self.describe(),ensure_ascii=False,indent=2),encoding='utf-8')
        return dest


def respond(audio, sr, mode='answer', seed=0, *, name='吉他', events=None, gate_db=-58., prior=None, gap=GAP, cache=None):
    if not 0<=int(seed)<=2147483647:
        raise ValueError('变奏序号超出范围。')
    x=np.asarray(audio,dtype='f')
    if not len(x) or x.ndim not in (1,2) or (x.ndim==2 and x.shape[1]!=2) or not np.isfinite(x).all():
        raise ValueError('请使用有效的单声道或立体声片段。')
    if sr<12000 or sr>48000 or len(x)>sr*MAX_SECONDS:
        raise ValueError('音频时长或采样率超出处理范围。')
    t0=time.perf_counter()
    full_scale=full_scale_fraction(x)
    if events is None:
        events=analyze(x,sr,gate_db=gate_db,prior=prior,cache=cache)
        if not events and full_scale>=.002:
            events=recover_chord(x,sr,gate_db)
    t1=time.perf_counter()
    if not events:
        if full_scale>=.002:
            raise ValueError("输入可能过载，未听到稳定的吉他音。请降低声卡或录音增益后重试。")
        raise ValueError('没有听到清晰的吉他起音。请检查输入通道和电平。')
    plan=compose(events,mode=mode,seed=int(seed))
    t2=time.perf_counter()
    bank=Voice(x,sr,events)
    reply=bank.render(plan)
    if not np.isfinite(reply).all():
        raise ValueError('合成异常，已取消回放。')
    t3=time.perf_counter()
    elapsed=dict(listen=(t1-t0)*1000,compose=(t2-t1)*1000,render=(t3-t2)*1000,total=(t3-t0)*1000)
    return Result(x,int(sr),events,plan,reply,bank.log,elapsed,str(name)[:110],gap,full_scale=full_scale)
