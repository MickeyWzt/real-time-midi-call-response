"""Local opt-in experiment. Needs the style parameters, never the demonstrations."""
import argparse
from datetime import datetime
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from fy.ear import BLOCK,SR
from fy.instrument import preload
from fy.live import Monitor,start
from fy.portable import EXAMPLE,choose_device
from fy.instrument import save
from fy.jam import mix
from fy.paths import ROOT
from .reference_player import StyleDuet


def check():
    audio,sr=sf.read(EXAMPLE,frames=SR*14,dtype='float32')
    assert sr==SR and audio.shape==(14*SR,)
    for rate in (48000,44100):
        x=audio if rate==SR else resample_poly(audio,147,160)
        p=StyleDuet()
        preload(p.synth.bank)
        p.step(np.zeros(BLOCK,'f'))
        mon=Monitor(p,.5,rate)
        y=np.zeros((rate//25,2),'f')
        peak=0.
        for buf in x.reshape(-1,len(y)):
            mon.callback(buf[:,None],y,len(y),None,False)
            assert np.array_equal(y[:,0],y[:,1]) and np.isfinite(y).all()
            peak=max(peak,float(abs(y).max()))
        assert .001<peak<1 and mon.total and not p.decoder.log
        print(rate,mon.summary(),flush=True)
    print('只用了公开样例和软件回调，未打开音频设备。')


def demo():
    x,sr=sf.read(EXAMPLE,dtype='float32')
    if sr!=SR or x.ndim!=1:raise ValueError('请核对预览 2 的示例文件。')
    x=np.pad(x,(0,(-len(x))%BLOCK+40*BLOCK))
    player=StyleDuet()
    preload(player.synth.bank)
    player.step(np.zeros(BLOCK,'f'))
    mon=Monitor(player,.5,SR)
    output=np.empty((len(x),2),'f')
    for buf,y in zip(x.reshape(-1,BLOCK),output.reshape(-1,BLOCK,2),strict=True):
        mon.callback(buf[:,None],y,BLOCK,None,False)
    if not mon.total or not np.array_equal(output[:,0],output[:,1]):
        raise RuntimeError('示例未能生成，请检查安装。')
    dest=ROOT/'takes'/datetime.now().strftime('study-%Y%m%d-%H%M%S-%f')
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/'duet.wav',mix(x,output[:,0]))
    print(mon.summary())
    print('合奏已保存',dest/'duet.wav')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--demo',action='store_true')
    args=parser.parse_args()
    if args.check:return check()
    if args.demo:return demo()
    device,channel,gain=(None,None),1,.5
    print('浮音吉他 · 示范学习实验 03 · 尼龙弦')
    print('戴上有线耳机并调低音量。两耳同时播放 AI，用声卡直接监听自己的琴。')
    print('只接新演奏，不载入示范。回车停止。不保存声音。')
    while True:
        try:
            action=input('\n1  开始合奏    2  声卡和音量    3  离线自检    4  生成示例    0  退出\n选择 > ').strip()
            if action=='0':return
            if action=='1' and input('输入 1 打开输入设备，回车取消 > ').strip()=='1':
                start(gain=gain,device=device,channel=channel,factory=StyleDuet)
            elif action=='2':
                d,c=choose_device()
                v=int(input('AI 音量 1–100，回车保持 > ').strip() or round(gain*100))
                if c<1 or not 1<=v<=100:raise ValueError('无效的通道或音量')
                device,channel,gain=d,c,v/100
            elif action=='3':check()
            elif action=='4':demo()
        except (KeyboardInterrupt,EOFError):
            return
        except Exception as exc:
            print('本轮未完成。',exc)

if __name__=='__main__':main()
