"""Independent audio-in/audio-out guitar engine for live, file and evaluation use."""
from __future__ import annotations
from dataclasses import dataclass,replace
from datetime import datetime
from io import BytesIO
import json,os,re,secrets,time
from pathlib import Path

import numpy as np
import soundfile as sf

from .features import mono,change_rate
from .instrument import ROOT,bank
from .detect import ear,contact
from .context_ear import context_ear
from .pitch import masks
from .texture import counter
from .hand import hand
from .brush import brush
from .language import artist
from .reading import Reading,interpret
from .events import Touch
from .dialogue import Context
from .player import imagine,Score,MODES
from .profile import Profile,infer_profile,weights,TONE_NAMES
from .acoustics import render
from .handoff import Handoff,decide,PACING
from .recovery import full_scale_fraction,recover_chord
from . import ghost,dynamics,meter

VERSION='2.0.0-preview.2'
TAKES=ROOT/'takes'
MAX_SECONDS=360
GAP=.32

def warmup():
    masks()
    meter.weights()
    from . import pressure,residue,perspective,countervoice
    perspective.weights()
    perspective.rooms()
    countervoice.weights()
    pressure.weights()
    residue.weights()
    for detector in (ear(),contact(),context_ear(),context_ear('paired_1')):
        detector.predict(np.zeros(7200,'f'),12000)
    counter().observe(np.zeros(1200,'f'))
    from .profile import TIMBRE_MODEL
    from . import timbre
    hand();brush();timbre.load(TIMBRE_MODEL);artist()
    from . import spans,phrasing,articulator,continuity,motion,trajectory,arc,relationship
    motion.weights()
    trajectory.weights(arc.MODEL)
    from . import overdrive,pedals
    overdrive.weights()
    pedals.load()
    articulator.weights(continuity.NAME)
    from . import surface,partials,nuance,stroke,mixture
    from . import grips,voices,changes,sonority,patience
    # Keep the first live chord from paying for deserialising these banks.
    context_ear(voices.MODEL)
    changes.weights()
    grips.library()
    sonority.model()
    from . import registers
    registers.weights()
    patience.load()
    mixture.weights()
    nuance.weights()
    nuance.weights(stroke.MODEL)
    partials.weights()
    articulator.weights(surface.NAME)
    spans.weights(phrasing.MODEL)
    spans.weights(relationship.NAME)
    from . import partner
    spans.weights(partner.MODEL)
    from . import development
    spans.weights(development.MODEL)
    from . import recall
    recall.weights()
    from . import continuum
    spans.weights(continuum.MODEL)
    from . import touchmap
    touchmap.weights()
    from . import voiced
    voiced.weights()
    for name in ('electric','steel','nylon','articulations','touch','touch_bridge','contact','soundboard'):bank(name)

def read_audio(source,*,max_seconds=MAX_SECONDS):
    with sf.SoundFile(source) as f:
        if f.samplerate<12000 or f.samplerate>192000:
            raise ValueError('请使用 12 至 192 kHz 的录音。')
        if f.channels not in (1,2):raise ValueError('请选用单声道或立体声录音。')
        if f.frames<=0 or f.frames>f.samplerate*max_seconds:
            if max_seconds!=MAX_SECONDS:
                raise ValueError(f'请使用不超过 {max_seconds} 秒的校准录音。')
            raise ValueError('请使用不超过 6 分钟的有效录音。')
        data,sr=f.read(dtype='float32'),f.samplerate
    if not np.isfinite(data).all():raise ValueError('录音包含无效采样。')
    if sr not in (16000,22050,24000,32000,44100,48000):
        data,sr=change_rate(data,sr,48000),48000
    return data,sr

def join(x,y,sr,gap=GAP):
    pad=np.zeros((max(0,round(sr*gap)),*x.shape[1:]),'f')
    return np.concatenate((x,pad,y),axis=0)

def wav(data,rate,subtype='PCM_24'):
    f=BytesIO()
    sf.write(f,data,rate,format='WAV',subtype=subtype)
    return f.getvalue()

def file_slug(text):
    return re.sub(r'[^\w-]+','-',str(text),flags=re.UNICODE).strip('-')[:45] or 'guitar'

def simple(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    raise TypeError(type(v).__name__)

def as_json(o,indent=None):
    return json.dumps(o,ensure_ascii=False,allow_nan=False,default=simple,indent=indent)

def transcribe(audio,sr,gate_db=-58.,*,cache=None,prior=None,paths=True):
    if len(audio)<=sr*23:
        return interpret(audio,sr,gate_db=gate_db,paths=paths,cache=cache,prior=prior)
    # Each clip has leading/trailing context. Only its central region owns
    # attacks. A genuine second attack just past a boundary remains visible.
    notes=[];noise=[];contacts=0;joins=[]
    step=16*sr;extra=2*sr
    for start in range(0,len(audio),step):
        low=max(0,start-extra);high=min(len(audio),start+step+extra)
        read=interpret(audio[low:high],sr,gate_db=gate_db,paths=paths)
        shift=low/sr
        for g in read.notes:
            t=g.t+shift
            if not start<=round(t*sr)<start+step:continue
            if notes and notes[-1].t+.047>t:
                if notes[-1].confidence>=g.confidence:continue
                notes.pop()
            if notes and notes[-1].t+notes[-1].duration>t:
                notes[-1]=replace(notes[-1],duration=max(.03,t-notes[-1].t))
            notes.append(replace(g,t=t,source=len(notes),
                       capture=(g.capture+shift if g.capture is not None else None)))
        for r in read.noises:
            t=r['start']+shift
            if start<=round(t*sr)<start+step:noise.append(dict(r,start=t))
        for r in read.joins:
            t=r['start']+shift
            if start<=round(t*sr)<start+step:joins.append(dict(r,start=t))
    return Reading(notes,noise,len(notes)+len(noise)+len(joins),tuple(joins))

@dataclass
class Result:
    audio:np.ndarray
    rate:int
    events:list
    plan:Score
    reply:np.ndarray
    routes:list
    milliseconds:dict
    name:str
    profile:Profile
    handoff:Handoff
    analysis:dict
    gap:float
    prepared_during_rest:bool=False
    stop_reason:str='file'
    full_scale:float=0.
    live:dict|None=None
    played:int|None=None
    completed:bool=False
    observation:dict|None=None
    measured_profile:Profile|None=None

    @property
    def audible(self):
        if self.played is None:return self.plan.gestures
        return self.plan.gestures[:self.played]

    @property
    def warning(self):
        tips=[]
        if self.full_scale>=.002:tips.append('录音可能过载，建议降低输入增益。')
        if self.events[0].articulation=='sustained-chord':
            tips.append('首个和弦根据余音估计，无法确定扫弦方向。')
        if self.profile.selection=='auto' and max(self.profile.probabilities)<.54:
            tips.append('自动判断的音色把握较低，可手动指定琴种。')
        if self.live and self.live.get('reason')=='late extension':tips.append('计算超时，后半句未能及时接上。')
        elif self.played is not None and self.played<len(self.plan.gestures):tips.append('听到续弹，已主动收声。')
        return ' '.join(tips)

    def commit(self,context):
        return context.commit(self.events,self.plan,self.measured_profile or self.profile,self.played,
                False if self.live and self.live.get('interrupted') else None)

    def track(self,kind):
        if kind=='input':return self.audio
        if kind=='reply':return self.reply
        if kind=='dialogue':
            gain=dynamics.playback_gain(self.profile.level)
            call=self.audio if gain>=1. else self.audio*gain
            # A file can end in the middle of a vibrating string. Fade
            # only the monitor copy, never the original or the analysis.
            if self.completed and len(call) and np.max(np.abs(call[-1]))>1.e-4:
                n=min(len(call),round(self.rate*.008))
                call=call.copy()
                ramp=np.sin(np.linspace(.5*np.pi,0.,n,dtype='f'))**2
                call[-n:]*=ramp[:,None] if call.ndim==2 else ramp
            return join(call,self.reply,self.rate,self.gap)
        raise ValueError('没有这条音轨。')

    def describe(self,full=True):
        return dict(version=VERSION,name=self.name,sample_rate=self.rate,
            channels=1 if self.audio.ndim==1 else self.audio.shape[1],
            input_seconds=round(len(self.audio)/self.rate,5),
            reply_seconds=round(len(self.reply)/self.rate,5),
            reply_at=round((len(self.audio)+round(self.rate*self.gap))/self.rate,5),
            estimated_bpm=round(60/self.plan.beat,1),estimated_key=self.plan.key,
            mode=self.plan.mode,seed=self.plan.seed,instrument=self.profile.family,
            tone=self.profile.describe(),personal_tone=self.routes[0].get('personal_tone') if self.routes else None,
            can_compare_tone=bool(self.profile.learned and self.measured_profile and len(self.events)>=3),
            intent=self.plan.intent.describe(),search=self.plan.search,
            analysis=self.analysis,handoff=self.handoff.describe(),live=self.live,completed=self.completed,
            full_scale_fraction=round(self.full_scale,6),warning=self.warning,
            dialogue_input_gain=round(dynamics.playback_gain(self.profile.level),6),
            stop_reason=self.stop_reason,prepared_during_rest=self.prepared_during_rest,
            call=[g.public(full) for g in self.events],answer=[g.public(full) for g in self.audible],
            audio_routes=self.routes[:len(self.audible)] if full else [],
            ms={k:round(float(v),2) for k,v in self.milliseconds.items()})

    def save(self,folder=TAKES):
        stamp=datetime.now().strftime('%Y%m%d-%H%M%S')
        dest=Path(folder)/(stamp+'-'+file_slug(self.name)+'-'+secrets.token_hex(3))
        dest.mkdir(parents=True,exist_ok=False)
        for k in ('input','reply','dialogue'):
            track=self.track(k)
            subtype='FLOAT' if np.max(np.abs(track),initial=0.)>1. else 'PCM_24'
            sf.write(dest/(k+'.wav'),track,self.rate,subtype=subtype)
        (dest/'performance.json').write_text(as_json(self.describe(),2),encoding='utf-8')
        return dest

def respond(audio,sr,mode='answer',seed=0,*,name='吉他',context=None,tone='auto',pacing='natural',
            events=None,gate_db=-58.,prior=None,cache=None,support=False,manual=False,reference=None,cancelled=None,
            launch=None,completed=False,connected=True,match_tone=True,shared_pulse=True,natural_voice=True,
            personal=None):
    def fresh():
        if cancelled is not None and cancelled():raise InterruptedError('演奏已继续')
    fresh()
    if not 0<=int(seed)<=2147483647:raise ValueError('变奏序号超出范围。')
    if mode not in MODES or tone not in TONE_NAMES or pacing not in PACING:raise ValueError('参数不在支持范围。')
    x=np.asarray(audio,dtype='f')
    if not x.size or x.ndim not in (1,2) or x.ndim==2 and x.shape[1]!=2 or not np.isfinite(x).all():
        raise ValueError('请使用有效的单声道或立体声片段。')
    if sr<12000 or sr>48000 or len(x)>sr*MAX_SECONDS:raise ValueError('音频时长或采样率超出范围。')
    if not -96<=gate_db<=-8:raise ValueError('门限应在 -96 至 -8 dB 之间。')
    if context is None:context=Context()
    t0=time.perf_counter()
    full=full_scale_fraction(x)
    if events is None:
        if cache is None:
            from .rolling import PhraseCache
            cache=PhraseCache()
        detected=transcribe(x,sr,gate_db,prior=prior,cache=cache)
        if cache:cache.release()
        fresh()
        events=detected.notes
        if not events and full>=.002:
            events=recover_chord(x,sr,gate_db)
        analysis=detected.describe()
        if events:
            # Reconcile the whole played phrase before a lone spurious
            # chord can steer the harmony, pickup inference or strum clock.
            # Cached/user-provided events and raw transcription stay intact.
            from . import single_line
            events,changes=single_line.resolve(x,sr,events)
            if changes:analysis['single_line']=changes
        if cache:analysis['reused_frames']=cache.prefix_frames
        analysis['pitched']=len(events)
    else:analysis=dict(pitched=len(events),unpitched=[],candidates=len(events))
    if not events:
        if full>=.002:raise ValueError('输入可能过载，没有听到稳定的吉他音。请降低录音增益。')
        raise ValueError('没有听到清晰的吉他起音。请检查输入通道和电平。')
    pulse=meter.listen(x,sr,events,cache)
    analysis['audio_pulse']=pulse.describe() if pulse else None
    t1=time.perf_counter()
    previous=context.last.profile if context.last else None
    taps=ghost.estimate(mono(x),sr,events)
    analysis['faint_contacts']=[t.public() for t in taps]
    profile=infer_profile(x,sr,events,previous=previous,selection=tone,touches=taps)
    measured=profile if personal is not None and reference is None else None
    observation=None
    if personal is not None:
        from .personal import observe
        from .timefeel import feel_from
        observation=observe(x,sr,events,profile,feel_from(events,acoustic=pulse),full,reference is not None)
        profile=personal.apply(profile,observation)
        analysis['personal']=dict(used=len(personal.styles),similar=observation.get('nearby',0),
                                  skipped=observation['reason'])
    if reference is not None:
        # A player can explicitly retain a captured timbre but still change
        # loudness, tuning, technique, key and pulse from one turn to the next.
        stamp=replace(reference.imprint,stop=profile.imprint.stop,body=profile.imprint.body,
                      contact=profile.imprint.contact)
        profile=replace(reference,level=profile.level,cents=profile.cents,selection='locked',
                        imprint=stamp,damping=profile.damping,muting=profile.muting,pressure=profile.pressure,
                        surface=profile.surface if profile.family==reference.family else reference.surface,
                        shading=profile.shading,
                        ringdown=profile.ringdown if profile.family==reference.family else reference.ringdown)
    t2=time.perf_counter()
    fresh()
    from . import voices,sonority
    groups=()
    harmonics=[]
    if len(events)>=4 and sum(g.multi for g in events[-32:])>=.38*min(32,len(events)):
        groups=voices.listen(x,sr,events,cache=cache,taps=taps)
        grid=getattr(cache,'raw',None)
        if grid is None:
            from .features import spectrum
            a=max(0.,len(x)/sr-16.)
            grid=spectrum(mono(x[round(a*sr):]),sr)
        else:
            a=max(0,len(grid)-1600)*.01
            grid=grid[-1600:]
        from . import chord_map
        harmonics=chord_map.analyze(x,sr,grid,a)
    analysis['parts']=[p.public() for p in groups]
    analysis['sounding_changes']=harmonics
    trace=max((tap.at+tap.size for tap in taps),default=None)
    completed=completed and launch is None
    plan=imagine(events,profile,context,mode,int(seed),support,acoustic=pulse,completed=completed,
                 contacts=groups,changes=harmonics,clock=(len(x)/sr,pacing,manual,trace),source=(x,sr),launch=launch)
    handoff=decide(events,plan.intent,len(x)/sr,pacing,manual=manual,
                   heard_until=trace,completed=completed,source=(x,sr) if completed else None)
    if shared_pulse:
        from . import phrase_clock
        plan,handoff=phrase_clock.arrange(plan,events,handoff,len(x)/sr,source=(x,sr))
    if personal is not None:
        plan=personal.express(plan,events)
    t3=time.perf_counter()
    fresh()
    gap=(round(handoff.requested*sr)-len(x))/sr
    def make(reply,routes):
        if not np.isfinite(reply).all() or np.max(abs(reply),initial=0.)<1.e-8:
            raise ValueError('生成的声音异常，已取消回放。')
        t4=time.perf_counter()
        elapsed=dict(listen=1000*(t1-t0),tone=1000*(t2-t1),compose=1000*(t3-t2),
                     render=1000*(t4-t3),total=1000*(t4-t0))
        return Result(x,int(sr),events,plan,reply,routes,elapsed,str(name)[:110],profile,
                      handoff,analysis,max(0.,gap),full_scale=full,completed=bool(completed),
                      observation=observation,measured_profile=measured)
    lead=None
    def publish(audio,log,stop):
        nonlocal lead
        if launch.announce(make(audio,log),stop):lead=(audio,stop)
    stage=launch.stage(plan) if launch is not None else 0
    reply,routes=render(plan,profile,int(sr),channels=x.ndim,check=fresh,stage=stage,
                 publish=publish,connected=connected,match_tone=match_tone and bool(profile.reference_tone.mirror),
                 steady=natural_voice,colour=natural_voice)
    if lead is not None:
        from .stream import splice
        reply,launch.seam=splice(lead[0],reply,lead[1],sr)
    if launch is not None:launch.full=len(reply)
    return make(reply,routes)
