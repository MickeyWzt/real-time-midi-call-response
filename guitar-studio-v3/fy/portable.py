"""Local launcher. No device is opened until a player explicitly chooses Live."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from .ear import SR,HZ,BLOCK,at48
from .jam import Duet,export
from .live import Monitor,start
from .paths import ROOT
from .instrument import preload

EXAMPLE = ROOT/'examples'/'duo.flac'
GUITARS = {'1':('nylon',False,'尼龙弦'), '2':('archtop',True,'拱面吉他 · 扫弦伴奏'),
           '3':('steel',False,'钢弦木吉他')}


def exercise(guitar,brush,rate,seconds,paced=False):
    """Exercise exactly the duplex callback, with a loop of licensed prerecorded input."""
    x,sr = sf.read(EXAMPLE,dtype='float32')
    if sr!=SR or x.ndim!=1:
        raise ValueError('示例文件不正确')
    if rate!=sr:
        x = resample_poly(x,147,160)
    width = rate//HZ
    audio = x[:len(x)//width*width].reshape(-1,width,1)
    player = Duet(instrument=guitar,brush=brush)
    preload(player.synth.bank)
    player.step(np.zeros(BLOCK,'f'))
    monitor = Monitor(player,.55,rate)
    out = np.empty((width,2),'f')
    elapsed,delay = [],[]
    peak = 0.
    t0 = time.perf_counter()
    missed = 0
    for k in range(round(seconds*HZ)):
        slot = t0+k/HZ
        if paced:
            wait = slot-time.perf_counter()
            if wait>0:
                time.sleep(wait)
        before = time.perf_counter()
        monitor.callback(audio[k%len(audio)],out,width,None,False)
        end = time.perf_counter()
        if paced:
            delay.append((before-slot)*1000)
            missed += int(end>slot+1/HZ)
        elapsed.append((end-before)*1000)
        if not np.isfinite(out).all() or not np.array_equal(out[:,0],out[:,1]):
            raise RuntimeError("输出校验失败")
        peak = max(peak,float(np.max(abs(out))))
    if monitor.total<1 or not .001<peak<1:
        raise RuntimeError('没有得到预期的吉他声')
    result = dict(guitar=guitar,rate=rate,seconds=seconds,blocks=monitor.count,gestures=monitor.total,
                  callback_ms=np.round(np.percentile(elapsed,[50,95,99,100]),3).tolist(),
                  overruns=monitor.deadlines,output_peak=round(peak,5),paced=paced)
    if paced:
        result.update(missed_deadlines=missed,max_start_delay_ms=round(max(delay),3))
    return result


def check():
    import sounddevice
    print('使用示例模拟输入，不打开麦克风。',flush=True)
    for guitar,brush,_ in GUITARS.values():
        for rate in (48000,44100):
            print(json.dumps(exercise(guitar,brush,rate,17)),flush=True)
    print('三把吉他和两种采样率均已生成声音。此检查不测硬件延迟。')


def generate(path,guitar,brush):
    x,rate = sf.read(path,dtype='float32')
    if len(x)<rate*2 or not np.isfinite(x).all():
        raise ValueError('请使用至少两秒的清晰吉他录音。')
    folder = ROOT/'takes'/str(time.time_ns())
    print('正在生成合奏，原文件不会被改动…',flush=True)
    doc = export(at48(x,rate),folder,'duet',instrument=guitar,brush=brush)
    print(f"合奏已生成 · {len(doc['gestures'])} 次动作\n{folder/'duet.wav'}")
    print("同一目录中的 duet-ai.wav 可单独试听 AI。")


def choose_device():
    import sounddevice as sd
    print(sd.query_devices())
    print('回车使用系统默认设备。输入、输出应使用相同的主机接口类型。')
    a = input('输入设备编号 > ').strip()
    b = input('输出设备编号 > ').strip()
    c = int(input('吉他所在的输入通道 [1] > ').strip() or '1')
    return (int(a) if a else None,int(b) if b else None),c


def menu():
    key,device,channel = '1',(None,None),1
    gain = .55
    while True:
        guitar,brush,label = GUITARS[key]
        print(f'\n浮音吉他  V3   /   {label}   /   AI 音量 {gain:.0%}')
        print('  1  戴耳机实时合奏       2  用自己的录音生成合奏')
        print('  3  选择吉他             4  声卡、通道与音量')
        print('  5  跑一段示例           6  离线自检           0  退出')
        action = input('选择 > ').strip()
        try:
            if action=='0':
                return
            if action=='1':
                start(guitar,brush,gain,device,channel)
            elif action=='2':
                s = input('拖入 WAV 或 FLAC 文件，按回车 > ').strip()
                if not s:
                    continue
                if os.name!='nt' and not Path(s).is_file():
                    parts = shlex.split(s)
                    if len(parts)!=1:
                        raise ValueError('一次只处理一段录音。')
                    s = parts[0]
                generate(Path(s.strip('"')).expanduser(),guitar,brush)
            elif action=='3':
                choice = input('1 尼龙弦   2 拱面吉他（伴奏扫弦）   3 钢弦 > ').strip()
                if choice in GUITARS:
                    key = choice
            elif action=='4':
                device,channel = choose_device()
                new = int(input('AI 音量 1–100，回车保持 > ').strip() or round(gain*100))
                if 1<=new<=100:
                    gain = new/100
            elif action=='5':
                generate(EXAMPLE,guitar,brush)
            elif action=='6':
                check()
        except (EOFError,KeyboardInterrupt):
            return
        except Exception as err:
            print('本次未完成。请检查文件或声卡设置。',err)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--example',action='store_true')
    parser.add_argument('--file',type=Path)
    parser.add_argument('--pace',type=int,default=0)
    args = parser.parse_args()
    if args.check:
        check()
    elif args.pace:
        print(json.dumps(exercise('nylon',False,SR,args.pace,True)),flush=True)
    elif args.example or args.file:
        generate(args.file or EXAMPLE,'nylon',False)
    else:
        try:
            menu()
        except (EOFError,KeyboardInterrupt):
            pass


if __name__=='__main__':
    main()
