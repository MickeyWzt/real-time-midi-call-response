"""The same stage on the duplex callback and during a local file rehearsal."""
from __future__ import annotations
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import time_ns
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from fy.ear import at48,BLOCK,SR
from fy.instrument import preload,dual_mono,loudness,match,save
from fy.live import Monitor,start
from fy.paths import WORK
from fy.portable import EXAMPLE
from duo_lab.tech.live import solo_anchor
from duo_lab.tech.stream import BufferedMonitor
from duo_lab.tech.examples import write_json
from duo_lab.tech.player import TechniqueDuet
from .stage import StageDuet

OUT=WORK/'imitate07'/'local'

def directory(kind,base=None):
    b=Path(base) if base is not None else OUT
    folder=b/(kind+'-'+str(time_ns()))
    folder.mkdir(parents=True,exist_ok=False)
    return folder


def instrument(relay,style,old=False):
    player=(TechniqueDuet if old else StageDuet)(relay=relay,feel=style)
    preload(player.synth.bank)
    player.step(np.zeros(BLOCK,'f'))
    return player


def perform(pcm,rate,relay=False,style='natural',old=False):
    block=rate//25
    if rate not in (44100,48000) or pcm.ndim!=1 or len(pcm)%block:raise ValueError('音频块长度异常。')
    player=instrument(relay,style,old)
    mon=Monitor(player,.5,rate)
    played=player.decoder.record=[]
    out=np.zeros((len(pcm),2),'f')
    for x,y in zip(pcm.reshape(-1,block),out.reshape(-1,block,2),strict=True):
        mon.callback(x[:,None],y,block,None,False)
    if not np.isfinite(out).all() or not np.array_equal(out[:,0],out[:,1]):
        raise RuntimeError('输出的采样值或声道异常。')
    notes=[dict(at=round(float(n.time-.04),6),pitch=int(n.pitch),string=int(6-n.string),
           velocity=round(float(n.velocity),6),hold=round(float(n.hold),6),role=role,kind=n.kind,
           source=int(n.source),take=int(n.take)) for role,n in played]
    info=dict(rate=rate,relay=relay,style=style,notes=notes,blocks=mon.count,overruns=mon.deadlines,
        max_ms=round(mon.longest_ms,4),handoffs=player.decoder.relay.trace if relay else [],
        checked=player.decoder.last_block.checked,withheld=player.decoder.last_block.cancelled,
        response=getattr(player.output,'coloured',0),unchanged=getattr(player.output,'kept',len(notes)))
    return out[:,0],info


def stage_file(path,style='natural',seconds=0.,base=None):
    if seconds<0. or not np.isfinite(seconds):raise ValueError('独奏时长需为非负数。')
    raw,rate=sf.read(path,dtype='float32')
    x=at48(raw,rate)
    if len(x)<2*SR or not np.isfinite(x).all() or np.std(x)<1.e-6:
        raise ValueError('请使用至少两秒、能听清吉他的录音。')
    stop=len(x)
    x[-720:]*=np.linspace(1.,0.,720)
    relay=seconds>0.
    # Never inform the model of the end of the recording. Wait for its
    # takeover decision and only trim the exported recording afterwards.
    pad=round(SR*(seconds+2.8 if relay else 1.6))
    x=np.pad(x,(0,pad+(-(stop+pad))%BLOCK))
    y,doc=perform(x,SR,relay,style)
    if not doc['notes'] or abs(y).max()<.0003:raise ValueError('没有听清有效的吉他演奏。')
    if relay:
        first=solo_anchor(doc,stop/SR)
        if first is None:print('没有确认有效的交接，保留实际演奏的结果。')
        else:
            cut=round(SR*(first+seconds))
            if cut>len(y):
                x=np.pad(x,(0,cut-len(y)+(-cut)%BLOCK))
                y,doc=perform(x,SR,relay,style)
            x,y=x[:cut],y[:cut].copy()
            end=max(1,min(int(.34*SR),round(seconds*SR*.25)))
            y[-end:]*=np.linspace(1.,0.,end)
            doc.update(solo_export_start=first,solo_export_seconds=seconds)
            doc['notes']=[n for n in doc['notes'] if n['at']<cut/SR]
    part=y[:stop] if abs(y[:stop]).max()>=.003 else y
    gain=float(np.clip(10**((loudness(dual_mono(x[:stop]))-loudness(dual_mono(part))-2.4)/20.),.02,25.))
    folder=directory('duet',base)
    doc['files']=[save(folder/(key+'.wav'),match([dual_mono(v)],target=-18.5)[0])
                  for key,v in [('duet',x+y*gain),('ai',y)]]
    write_json(folder/'techniques.json',doc)
    print('合奏与 AI 单轨已保存在',folder,flush=True)
    return folder


def live(style,relay,device,channel,gain,extra):
    start(gain=gain,device=device,channel=channel,
          factory=partial(StageDuet,relay=relay,feel=style),
          monitor_factory=partial(BufferedMonitor,extra=extra))


def self_test():
    x,s=sf.read(EXAMPLE,frames=10*SR,dtype='float32')
    if s!=SR or x.ndim!=1:raise ValueError('内置示例格式异常。')
    demo=np.r_[x,np.zeros(8*SR,'f'),x[:4*SR]]
    rows=[]
    for rate in (SR,44100):
        width=rate//25
        pcm=demo if rate==SR else resample_poly(demo,147,160)
        for relay in (False,True):
            y,d=perform(pcm,rate,relay)
            ref,c=perform(pcm,rate,relay,old=True)
            if (d['notes']!=c['notes'] or d['handoffs']!=c['handoffs'] or not d['response']
                    or np.array_equal(y,ref) or abs(y).max()>=1.):
                raise RuntimeError('演奏内容、音色或音量自检失败。')
            if (max(abs(y[14*rate:17*rate]))>.002)!=relay:raise RuntimeError('交接自检失败。')
            if relay and any(n['at']>18.18 and n['role']=='solo' for n in d['notes']):
                raise RuntimeError('未及时交还主奏。')
            extra=int(relay)
            data=np.pad(pcm,(0,extra*width))
            out=np.empty((len(data),2),'f')
            with BufferedMonitor(instrument(relay,'natural'),.5,rate,extra=extra) as mon:
                for a,b in zip(data.reshape(-1,width),out.reshape(-1,width,2),strict=True):
                    mon.callback(a[:,None],b,width,None,False)
                    mon.wait()
            if (mon.starved or out[:extra*width].any() or not np.array_equal(*out.T)
                    or not np.array_equal(out[extra*width:,0],y)):
                raise RuntimeError('播放缓冲自检失败。')
            print(rate,'Hz','接力' if relay else '跟停',len(d['notes']),'次动作，',
                  d['response'],'次使用真人示范学到的触弦，双声道一致。',flush=True)
            rows.append(dict(rate=rate,relay=relay,contacts=len(d['notes']),changed=d['response'],extra=extra))
    return rows
