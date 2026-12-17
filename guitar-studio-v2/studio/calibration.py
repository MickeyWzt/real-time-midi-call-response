"""Compare the player's sound with a reconstruction of the same gestures."""
from dataclasses import replace
from types import SimpleNamespace
import threading
import time
import numpy as np
from scipy import signal
from . import acoustics, player, toneprint
from .features import mono
from .events import Touch
from .strings import TUNING

MAX_SECONDS = 24


def reconstruct(p, events, rate, check=None):
    gestures = [replace(g, articulation=g.articulation.removesuffix('-like')) for g in events]
    plan = player.Score(gestures, SimpleNamespace(turn=0,support=False), 'answer', 928, {})
    mirror, _ = acoustics.render(plan, p, rate, connected=True, check=check)
    return plan, toneprint.observe(mirror, rate, gestures)


def match(p, events, rate, check=None):
    plan, measured = reconstruct(p,events,rate,check)
    if not measured.notes:
        raise ValueError('参考演奏的有效声音不足，请让单音多响一会儿。')
    signature = replace(p.reference_tone, mirror=measured.bands)
    return replace(p,reference_tone=signature), plan


def open_run(x,rate,events):
    """Recognize a deliberate standard low-to-high tuning pass, or abstain.

    A note on E4 could be a fretted B string. Only assign known strings after
    observing six separated onsets, periodicity at all six open pitches and
    agreement with the transcriber. Keep subsequent free playing intact.
    """
    matched = []
    agreement = 0
    for g in events:
        i = len(matched)
        if matched and g.t-matched[-1].t<.56:
            continue
        if (not i and g.t>4.) or (i and g.t-matched[-1].t>3.):
            return None
        pitch = TUNING[i]
        lag = rate/(440.*2.**((pitch-69)/12.))
        clip = x[round((g.t+.043)*rate):round((g.t+.32)*rate)]
        if len(clip)<.14*rate:
            return None
        clip = clip-clip.mean()
        ac = signal.correlate(clip,clip,method='fft')[len(clip)-1:]
        ratio = ac[round(lag*.981):round(lag*1.019)+1].max()/max(1.e-8,ac[0])
        if ratio<.65:
            return None
        agreement += int(pitch in g.notes)
        matched.append(g)
        if len(matched)==6:
            break
    if len(matched)!=6 or agreement<4:
        return None
    tail = [g for g in events if g.t>matched[-1].t+.56]
    anchors = []
    for i,g in enumerate(matched):
        end = matched[i+1].t if i<5 else tail[0].t if tail else len(x)/rate
        end = min(end,g.t+1.6)
        # Repeated delay taps stay in the signal and out of the control list.
        anchors.append(Touch(g.t,min(end-g.t,max(.49,g.duration)),
                             ((i,TUNING[i]),),gain=g.gain,confidence=g.confidence))
    return anchors+tail


def prepare(audio, rate, family='auto', check=None):
    """Learn only from the calibration performance, with no conversation state."""
    from . import engine, profile, ghost
    if not 2.5*rate <= len(audio) <= rate*MAX_SECONDS:
        raise ValueError('请录制 2.5 至 24 秒，建议用 12 至 18 秒覆盖低音和高音。')
    x = mono(audio)
    if not np.isfinite(x).all() or np.percentile(abs(x),98)<.001:
        raise ValueError('声音太弱，请检查输入通道和增益。')
    if np.mean(abs(x)>.998)>.001:
        raise ValueError('录音有明显削波，请调低输入增益再录。')
    if toneprint.weights() is None:
        raise ValueError('找不到本地音色校准模型，原有音色未变。')
    if check:check()
    events = engine.transcribe(x,rate).notes
    guided = open_run(x,rate,events)
    if guided:
        events=guided
    if len(events)<3 or len({v for g in events for v in g.notes})<3:
        raise ValueError('不同音高太少，请从低到高分开拨弦，让每个音停留约一秒。')
    if check:check()
    p = profile.infer_profile(x,rate,events,touches=ghost.estimate(x,rate,events),
                              family_hint=family,calibrating=True)
    if not p.reference_tone.notes:
        raise ValueError('没有提取到可用的音色。请靠近麦克风或检查声卡。')
    if guided:p=replace(p,reference_tone=replace(p.reference_tone,standard_open=True))
    return match(p,events,rate,check)


def details(p):
    sig = p.reference_tone
    return dict(family=p.family,drive=round(p.drive,2),seconds=round(sig.seconds,1),
                notes=sig.notes,singles=sig.singles,strings=len(sig.coverage),
                calibrated=bool(sig.mirror),standard_open=sig.standard_open)


def audition(p,check=None):
    """Same fixed notes on every guitar, with a new chord and natural release."""
    notes = [Touch(.13+.61*i,.64,((i,v),),gain=.91) for i,v in enumerate(TUNING)]
    notes.append(Touch(4.16,1.84,tuple(enumerate((40,47,52,55,59,64))),
                       gain=1.11,up=False,spread=.079,root=4,quality='m',articulation='strum'))
    plan = player.Score(notes,SimpleNamespace(turn=0,support=False),'answer',712,{})
    clips = {}
    for version in ('old','new'):
        y,log = acoustics.render(plan,p,48000,check=check,connected=True,match_tone=version=='new')
        if version=='new' and not log[0]['tone_match']['applied']:
            raise ValueError('这次校准未生效，请重新提取。')
        if not np.isfinite(y).all() or abs(y).max()<1.e-7:
            raise ValueError('试音失败，请检查录音。')
        clips[version] = y
    return clips


class Recorder:
    """One bounded, input-only recording. Release the device before analysis."""
    def __init__(self):
        self.done = threading.Event()
        self.meter = None

    def capture(self, device, channel, cancel):
        import sounddevice as sd
        sr = device['rates'][0]
        if not 0<=channel<device['channels']:
            raise ValueError('输入通道不可用。')
        data = np.empty(sr*MAX_SECONDS,'f')
        count = 0
        bad = False

        def receive(frames,n,stamp,status):
            nonlocal count,bad
            if status.input_overflow:
                bad = True
            take = min(n,len(data)-count)
            if take:
                x = frames[:take,channel]
                data[count:count+take]=x
                count += take
                self.meter = dict(seconds=round(count/sr,2),peak=float(abs(x).max()))
            if count>=len(data) or cancel.is_set():
                self.done.set()
                raise sd.CallbackStop

        try:
            with sd.InputStream(device=device['index'],channels=device['channels'],samplerate=sr,
                                callback=receive,dtype='float32',blocksize=1024,latency='high'):
                deadline = time.monotonic()+MAX_SECONDS+1
                while not self.done.wait(.05) and not cancel.is_set() and time.monotonic()<deadline:
                    pass
        except sd.PortAudioError as exc:
            raise ValueError('无法打开输入，请检查设备和通道。') from exc
        finally:
            self.meter = None
        if cancel.is_set():
            raise ValueError('已取消录音。')
        if bad:
            raise ValueError('采集时出现丢帧，请关闭占用声卡的程序后重录。')
        return data[:count],sr
