"""Duplex player. Use headphones or a direct guitar input. No recording to disk."""
import argparse
from contextlib import nullcontext
import math
import time
import numpy as np
from scipy import signal
from .ear import BLOCK, SR, HZ
from .instrument import preload
from .jam import Duet


class Converter:
    """Block boundaries coincide with integer multiples of the polyphase ratio."""
    def __init__(self,src,dst):
        g = math.gcd(src,dst)
        self.up,self.down = dst//g, src//g
        n = max(self.up,self.down)
        self.fir = signal.firwin(20*n+1,1/n,window=('kaiser',6)).astype('f')*self.up
        self.last = np.zeros(self.down,'f')
        self.size = dst//HZ

    def __call__(self,x):
        a = np.concatenate([self.last,x])
        self.last[:] = x[-self.down:]
        start = self.up
        return signal.upfirdn(self.fir,a,self.up,self.down)[start:start+self.size]


class Monitor:
    def __init__(self,duet,gain,rate=SR,channel=1):
        if rate not in (44100,48000) or channel<1:
            raise ValueError("需要 44.1 或 48 kHz 和有效输入通道。")
        self.duet = duet
        self.gain = gain
        self.channel = channel-1
        self.frames = rate//HZ
        self.convert_in = Converter(rate,SR) if rate!=SR else None
        self.convert_out = Converter(SR,rate) if rate!=SR else None
        self.deadlines = self.errors = self.count = self.total = 0
        self.peak = self.longest_ms = 0.

    def callback(self,indata,outdata,frames,when,status):
        start = time.perf_counter()
        if status:
            self.errors += 1
        if frames!=self.frames:
            outdata.fill(0)
            raise ValueError('Unexpected block size')
        x = indata[:,self.channel].copy()
        out = self.duet.pending
        if self.convert_in:
            x = self.convert_in(x)
            out = self.convert_out(out)
        outdata[:] = out[:,None]*self.gain
        self.peak = max(self.peak,float(np.max(np.abs(x))))
        self.duet.step(x)
        log = self.duet.decoder.log
        self.total += len(log)
        log.clear()
        self.count += 1
        elapsed = time.perf_counter()-start
        self.deadlines += int(elapsed>=1/HZ)
        self.longest_ms = max(self.longest_ms,elapsed*1000)

    def summary(self):
        return (f"已处理 {self.count/HZ:.1f} 秒，AI 演奏 {self.total} 次，"
                f"最慢一块 {self.longest_ms:.1f} ms，超时 {self.deadlines} 次，"
                f"声卡状态提示 {self.errors} 次，输入峰值 {20*np.log10(max(1e-6,self.peak)):.1f} dBFS")


def start(instrument='nylon',brush=False,gain=.55,device=(None,None),channel=1,*,factory=Duet,
          monitor_factory=None):
    import sounddevice as sd
    if not 0<gain<=1 or channel<1:
        raise ValueError("音量取值 0 到 1，输入通道从 1 开始。")
    inp = sd.query_devices(device[0],'input')
    out = sd.query_devices(device[1],'output')
    if inp['hostapi']!=out['hostapi']:
        raise ValueError("输入和输出请选择同一种声卡接口类型。")
    if channel>inp['max_input_channels']:
        raise ValueError("该设备没有这个输入通道。")
    print(f"输入 {inp['name']} · 通道 {channel}\n输出 {out['name']}")
    print("请使用耳机。只播放 AI，不保存麦克风声音。正在预载音源…",flush=True)
    player = factory(instrument=instrument,brush=brush)
    preload(player.synth.bank)
    player.step(np.zeros(BLOCK,dtype='f'))
    last_error = None
    for rate in (48000,44100):
        for ch in dict.fromkeys([channel,max(channel,min(2,inp['max_input_channels']))]):
            for outs in dict.fromkeys([min(2,out['max_output_channels']),1]):
                mon = (monitor_factory or Monitor)(player,gain,rate,channel)
                try:
                    stream = sd.Stream(device=device,samplerate=rate,channels=(ch,outs),
                                       dtype='float32',blocksize=rate//HZ,callback=mon.callback,latency='low')
                except sd.PortAudioError as exc:
                    last_error = exc
                    continue
                with (mon if monitor_factory else nullcontext()), stream:
                    print(f"已打开 {rate} Hz，驱动报告输入/输出缓冲 {stream.latency[0]*1000:.1f} / {stream.latency[1]*1000:.1f} ms。")
                    try:
                        input('可以开始弹了。按回车停止。\n')
                    except (KeyboardInterrupt,EOFError):
                        pass
                    active = stream.active
                print(mon.summary())
                if not active:
                    raise RuntimeError("音频流提前中断，请检查设备。")
                if mon.peak<.001:
                    print("输入很弱，请检查麦克风权限、声卡通道和增益。")
                return
    raise RuntimeError(f"无法打开音频设备。请把输入、输出设为相同采样率，尝试 48 或 44.1 kHz。{last_error}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--instrument',choices=['nylon','steel','archtop'],default='nylon')
    p.add_argument('--brush',action='store_true')
    p.add_argument('--list',action='store_true')
    p.add_argument('--input',type=int)
    p.add_argument('--output',type=int)
    p.add_argument('--channel',type=int,default=1)
    p.add_argument('--gain',type=float,default=.55)
    args = p.parse_args()
    if args.list:
        import sounddevice as sd
        print(sd.query_devices())
        return
    start(args.instrument,args.brush,args.gain,(args.input,args.output),args.channel)


if __name__=='__main__':
    main()
