"""Local player for 06. No audio input is opened during import or self-test."""
from __future__ import annotations
import argparse
from collections import Counter
from functools import partial
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from fy.ear import at48,BLOCK,SR
from fy.live import Monitor,start
from fy.instrument import dual_mono,loudness,match,preload,save
from fy.portable import EXAMPLE,choose_device
from .player import TechniqueDuet
from .stream import BufferedMonitor
from .examples import HOME,write_json

NAMES={'natural':'自然','fingerstyle':'指弹','rhythm':'节奏'}
HELP={'natural':'少加装饰，留出主奏空间','fingerstyle':'独奏时可加入轮指、泛音和敲击',
      'rhythm':'伴奏时可轻扫，独奏时可轮扫'}

def callback(pcm,rate,feel,relay):
    if pcm.ndim!=1 or len(pcm)%(rate//25) or not np.isfinite(pcm).all():raise ValueError('输入格式')
    p=TechniqueDuet(relay=relay,feel=feel)
    preload(p.synth.bank)
    p.step(np.zeros(BLOCK,'f'))
    mon=Monitor(p,.5,rate)
    played=p.decoder.record=[]
    output=np.empty((len(pcm),2),'f')
    for x,y in zip(pcm.reshape(-1,rate//25),output.reshape(-1,rate//25,2),strict=True):
        mon.callback(x[:,None],y,len(x),None,False)
    assert np.array_equal(*output.T) and np.isfinite(output).all()
    logged=[dict(at=round(float(n.time-.04),6),role=role,kind=n.kind,string=6-n.string,
                 pitch=n.pitch,velocity=round(float(n.velocity),4)) for role,n in played]
    return output[:,0],dict(rate=rate,style=feel,relay=relay,notes=logged,
        blocks=mon.count,overruns=mon.deadlines,max_ms=round(mon.longest_ms,3),
        cancelled=p.decoder.cut,handoffs=p.decoder.relay.trace if relay else [],
        reviewed=p.decoder.last_block.checked,withheld=p.decoder.last_block.cancelled,
        withdrawals=list(p.decoder.last_block.recent))

def check_device_path(pcm,rate,reference,extra):
    """Run the actual device handler. Offline, wait between synthetic blocks."""
    p=TechniqueDuet(relay=True,feel='natural')
    preload(p.synth.bank)
    p.step(np.zeros(BLOCK,'f'))
    block=rate//25
    x=np.pad(pcm,(0,block*extra))
    result=np.empty((len(x),2),'f')
    with BufferedMonitor(p,.5,rate,extra=extra) as device:
        for a,b in zip(x.reshape(-1,block),result.reshape(-1,block,2),strict=True):
            device.callback(a[:,None],b,block,None,False)
            device.wait()
    if (device.starved or not np.array_equal(*result.T) or result[:block*extra].any()
            or not np.array_equal(result[block*extra:,0],reference)):
        raise RuntimeError('缓冲后的回放与原输出不一致')
    print(rate,'Hz，额外缓冲',extra*40,'ms，双声道逐样本一致。',flush=True)
    return dict(extra_ms=extra*40,drops=device.starved,matched=True)

def self_test():
    x,rate=sf.read(EXAMPLE,frames=SR*10,dtype='float32')
    if rate!=SR or x.ndim!=1:raise ValueError('内置示例格式不符')
    x[-1000:]*=np.linspace(1.,0.,1000)
    demo=np.concatenate([x,np.zeros(8*rate,'f'),x[:4*rate]])
    checks=[]
    for rate in (48000,44100):
        pcm=demo if rate==48000 else resample_poly(demo,147,160)
        for style,relay in (('natural',False),('natural',True),('fingerstyle',True),('rhythm',False)):
            out,log=callback(pcm,rate,style,relay)
            notes=log.pop('notes')
            mid=out[14*rate:17*rate]
            if not .003<max(abs(out))<1.:raise ValueError('输出异常')
            if relay:
                assert any(q['kind']=='return' for q in log['handoffs'])
                assert max(abs(mid))>.003
                assert not any(q['role']=='solo' and q['at']>18.18 for q in notes)
            else:
                assert not mid.any()
                assert all(q['role']!='solo' for q in notes)
            log['counts']=dict(Counter(q['kind'] for q in notes))
            if relay and style=='natural':
                log['device_callbacks']=[check_device_path(pcm,rate,out,k) for k in (0,1)]
            checks.append(log)
            print(rate,NAMES[style],'接力' if relay else '跟停',len(notes),'次触弦或敲击，最慢',
                  log['max_ms'],'ms，超时',log['overruns'],'次',flush=True)
    write_json(HOME/'live-check.json',checks)
    print('完成离线自检，未打开声卡或麦克风。')

def solo_anchor(doc,end):
    """A file may contain a long final rest, or more than one handoff.

    Preserve the complete source even when its last rest already started a
    solo. Count extra seconds from EOF in that case. A previous, interrupted
    solo cannot qualify as a handoff at the end of the file.
    """
    changes=[r for r in doc['handoffs'] if r['kind'] in ('return','takeover')]
    if not changes or changes[-1]['kind']!='takeover':return None
    since=changes[-1]['t']
    first=next((n['at'] for n in doc['notes'] if n['role']=='solo' and n['at']>=since),None)
    return max(first,end) if first is not None else None

def from_file(path,feel='natural',seconds=0.):
    seconds=float(seconds)
    if not np.isfinite(seconds) or seconds<0:raise ValueError('独奏秒数需要是非负数')
    src,rate=sf.read(path,dtype='float32')
    x=at48(src,rate)
    if len(x)<SR*2 or not np.isfinite(x).all() or abs(x).max()<1.e-5:
        raise ValueError('请提供至少两秒可听清的吉他录音。')
    relay=seconds>0
    stop=len(x)
    x[-720:]*=np.linspace(1.,0.,720)
    pad=round(SR*(seconds+2.2 if relay else 1.6))
    x=np.pad(x,(0,pad+(-(stop+pad))%BLOCK))
    y,doc=callback(x,SR,feel,relay)
    if not doc['notes'] or abs(y).max()<.0003:raise ValueError('没有听清琴声，请检查输入音量。')
    if relay:
        # Stop the exported audition at the requested duration after
        # takeover. The player itself neither reads the endpoint nor loops.
        first=solo_anchor(doc,stop/SR)
        if first is not None and first+seconds>len(x)/SR:
            x=np.pad(x,(0,round(SR*(first+seconds+1.-len(x)/SR)/BLOCK)*BLOCK))
            y,doc=callback(x,SR,feel,True)
        if first is not None:
            cut=round(SR*(first+seconds))
            y=y[:cut].copy()
            x=x[:cut]
            doc['notes']=[n for n in doc['notes'] if n['at']<first+seconds]
            doc['solo_export_start']=first
            doc['solo_export_seconds']=seconds
            m=min(len(y),int(.37*SR),max(1,int(seconds*SR*.25)))
            y[-m:]*=np.linspace(1.,0.,m)
        else:print('没有确认有效的接力入口，只保留已产生的合奏。')
    # Fixed relative gains across the whole track. No time compression.
    active=y[:stop]
    ref=active if abs(active).max()>.003 else y
    adjust=float(np.clip(10**((loudness(dual_mono(x[:stop]))-loudness(dual_mono(ref))-2.)/20),.02,25.))
    folder=HOME/'local'/str(time.time_ns())
    folder.mkdir(parents=True)
    save(folder/'duet.wav',match([dual_mono(x+adjust*y)])[0])
    save(folder/'ai.wav',match([dual_mono(y)])[0])
    write_json(folder/'techniques.json',doc)
    print('合奏和 AI 单轨已保存在本机',folder)
    return folder

def menu():
    feel='natural'
    extra=0
    device,channel,gain=(None,None),1,.47
    print('浮音吉他  /  06     两耳相同，实时演奏不保存输入。')
    print('用有线耳机听 AI，自己的吉他用声卡直接监听。设备打开后，按回车停止。')
    while True:
        try:
            print(f'\n{NAMES[feel]} · {HELP[feel]}   /   AI 音量 {gain:.0%}')
            print('1   普通合奏，人停琴停       2   接力独奏，重新拨弦拿回主奏')
            print('3   切换风格                 4   声卡、通道与音量')
            print('5   用本地录音试弹           6   离线自检')
            print('7   切换播放缓冲，当前'+('稳定，额外 40 ms' if extra else '低延迟，无额外等待')+'      0   退出')
            code=input('选择 > ').strip()
            if code=='0':return
            if code in ('1','2'):
                if code=='2':print('先弹几小节，再停约两秒。长休止也可能触发接力。')
                if input('输入 1 打开设备，直接回车取消 > ').strip()=='1':
                    start(gain=gain,device=device,channel=channel,
                          factory=partial(TechniqueDuet,relay=code=='2',feel=feel),
                          monitor_factory=partial(BufferedMonitor,extra=extra))
            elif code=='3':
                v=input('1 自然   2 指弹   3 节奏     回车保持 > ').strip()
                feel={'1':'natural','2':'fingerstyle','3':'rhythm'}.get(v,feel)
            elif code=='4':
                dev,ch=choose_device()
                value=int(input('音量 1–100，回车保持 > ').strip() or round(gain*100))
                if ch<1 or not 1<=value<=100:raise ValueError('请检查通道和音量。')
                device,channel,gain=dev,ch,value/100
            elif code=='5':
                path=input('拖入单人吉他录音，按回车 > ').strip().strip('"')
                if path:
                    seconds=float(input('结尾接力独奏几秒，直接回车跟停 > ').strip() or 0.)
                    from_file(Path(path),feel,seconds)
            elif code=='6':self_test()
            elif code=='7':extra=1-extra
        except (KeyboardInterrupt,EOFError):return
        except Exception as exc:print('本轮未完成。',exc)

def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group()
    g.add_argument('--check',action='store_true')
    g.add_argument('--file',type=Path)
    p.add_argument('--feel',choices=list(NAMES),default='natural')
    p.add_argument('--seconds',type=float,default=0.)
    args=p.parse_args()
    if args.check:self_test()
    elif args.file:from_file(args.file,args.feel,args.seconds)
    else:menu()

if __name__=='__main__':main()
