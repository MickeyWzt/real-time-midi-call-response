"""07 listening, transcription, retake and duet. Everything stays on this PC."""
from __future__ import annotations
import argparse,hashlib,sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import soundfile as sf
from fy.instrument import SR,dual_mono,save
from .balance import matched
from fy.paths import MODELS
from fy.portable import choose_device,EXAMPLE
from duo_lab.tech.examples import write_json
from duo_lab.tech.live import NAMES
from .perform import directory,stage_file,live,self_test
from .session import prepare,transcribe,study,freeze,replay,fingerprint,read,PASSES
from .score_io import export,load_tab

FILES={'human':'01-human','plain':'02-previous','trained':'03-independent','coached':'04-guided'}
GUIDE="""先听 compare.wav。同一段依次为真人、原来的 AI、只看谱的 AI、对照录音练习过的 AI。
如只想判断是否学会，比较 02-previous 和 03-independent。04-guided 用了本段的音色、力度和微小音高变化，只代表模仿练习。
各轨左右声道相同，做了整体响度匹配。所有 WAV 都是 48 kHz。未改变你的原文件，也没有把这段录音写回模型。
sheet.json 只含长度、节拍和音符。可把它单独拿回菜单 2，验证只看谱的结果。
notes.csv 中的弦、品位和动作是 AI 安排的，检出分数是模型输出。notes.mid 保留实际时间，每根弦独占一个通道，力度固定。
practice.npz 仅用于复现第四遍。里面有按音符提取的演奏参数，和原始录音一样请妥善保管。
报告为工程误差记录。分数不能直接判断演奏是否好听。
"""

def model_ids():
    return {name:hashlib.sha256((MODELS/(name+'07.npz')).read_bytes()).hexdigest()
            for name in ['response','modes','hear']}


def clips(folder,items):
    def edge(x):
        z=x.copy()
        n=min(110,len(x)//2)
        z[:n]*=np.linspace(0.,1.,n)
        z[-n:]*=np.linspace(1.,0.,n)
        return dual_mono(z)
    tracks=matched([edge(x) for x in items.values()])
    rows=[]
    rest=np.zeros((round(.58*SR),2),'f')
    cursor=0
    for name,y in zip(items,tracks,strict=True):
        if rows:cursor+=len(rest)
        row=save(folder/(FILES[name]+'.wav'),y)
        row['starts_at']=round(cursor/SR,5)
        rows.append(row)
        cursor+=len(y)
    if len(tracks)>1:
        # Stream whole tracks. Combining all four here and reading them
        # back in one allocation is wasteful for long microphone recordings.
        with sf.SoundFile(folder/'compare.wav',mode='x',samplerate=SR,channels=2,subtype='PCM_16') as f:
            for i,y in enumerate(tracks):
                if i:f.write(rest)
                f.write(y)
        info=sf.info(folder/'compare.wav')
        if info.frames!=cursor or info.channels!=2:raise RuntimeError('试听文件长度异常。')
    return rows


def practice(path,base=None,start=0.,length=None,rounds=PASSES):
    if not np.isfinite(start) or start<0 or (length is not None and not .5<=length<=600.):
        raise ValueError('请指定有效的起点和片段时长。')
    with sf.SoundFile(path) as f:
        rate=f.samplerate
        if rate<8000 or rate>384000 or f.channels>2:raise ValueError('请使用单声道或双声道录音。')
        first=round(start*rate)
        frames=len(f)-first if length is None else min(len(f)-first,round(length*rate))
        if frames<rate*.5:raise ValueError('有效录音过短，至少需要半秒。')
        if frames>600*rate:raise ValueError('单次练习最长十分钟，请用 --start 和 --length 选一小段。')
        f.seek(first)
        x,ref=prepare(f.read(frames,dtype='float32'),rate)
    before=model_ids()
    print('1/3  正在从单人录音里辨认音符。',flush=True)
    events,tab=transcribe(x,rate)
    print('2/3  排好',len(tab.notes),'次触弦。先只看谱弹，再单独对照原声练习。',flush=True)
    r=study(tab,ref,rounds)
    print('3/3  正在验证能否脱离原声重弹、导出谱子和试听。',flush=True)
    folder=directory('practice',base)
    export(folder,r.tab,events,r.moves)
    frozen=folder/'practice.npz'
    freeze(frozen,r)
    check,exact=replay(frozen)
    if not exact and not np.allclose(check,r.versions['coached'],atol=1.e-6):
        raise RuntimeError('重弹验证未通过。')
    del check
    if load_tab(folder/'sheet.json')!=r.tab or before!=model_ids():
        raise RuntimeError('谱子或冻结模型验证失败。')
    report=dict(sample_rate=SR,source_start=start,duration=r.tab.length,detected=len(events),played=len(tab.notes),
        unassigned=len(events)-len(tab.notes),models=before,retake_exact=exact,
        independent=fingerprint(r.versions['trained']),chosen=r.chosen,passes=r.feedback,metrics=r.metrics)
    report['files']=clips(folder,r.versions)
    write_json(folder/'report.json',report)
    (folder/'说明.txt').write_text(GUIDE,encoding='utf-8-sig')
    print('完成，先听 compare.wav。结果保存在',folder,flush=True)
    return folder


def repeat(path,base=None):
    if path.suffix.lower()=='.json':
        _,x,y=read(load_tab(path))
        tracks={'plain':x,'trained':y}
        status=dict(independent=fingerprint(y),reference_used=False)
    elif path.suffix.lower()=='.npz':
        y,exact=replay(path)
        tracks={'coached':y}
        status=dict(retake_exact=exact,reference_parameters_used=True)
        if not exact:print('输出与原环境有数值差异。请核对模型及程序版本。')
    else:raise ValueError('请提供 sheet.json 或 practice.npz。')
    folder=directory('retake',base)
    status['files']=clips(folder,tracks)
    write_json(folder/'report.json',status)
    print('重弹完成，保存在',folder,flush=True)
    return folder


def check():
    import json
    with TemporaryDirectory() as tmp:
        here=Path(tmp)
        folder=practice(EXAMPLE,here,0.,6.)
        old=json.loads((folder/'report.json').read_bytes())
        p=repeat(folder/'sheet.json',here)
        again=json.loads((p/'report.json').read_bytes())
        if old['independent']!=again['independent'] or not old['retake_exact']:
            raise RuntimeError('独立重弹或对照练习验证失败。')
        print('临时试听已核对，即将清理。两种重弹均与第一次逐采样一致。',flush=True)
    rows=self_test()
    print('通过',len(rows),'项合奏自检，未打开麦克风。',flush=True)


def menu():
    feel='natural'
    device,channel,gain,extra=(None,None),1,.47,0
    print('浮音吉他  /  07     本地实验版，左右声道相同。')
    print('现场只听当前输入。对照练习会单独保存结果，不改变现场模型。')
    while True:
        try:
            print('\n1   导入单人吉他录音，扒谱并对照重弹   2   只用谱子或练习参数重弹')
            print('3   拿一段本地录音试合奏               4   离线自检')
            print('5   现场合奏，人停琴停                 6   现场接力，停下后 AI 独奏')
            print('7   风格 /',NAMES[feel],'                        8   设备、输入通道与 AI 音量',f'{gain:.0%}')
            print('9   切换延迟 /',('稳定，额外 40 ms' if extra else '低延迟'),'             0   退出')
            code=input('选择 > ').strip()
            if code=='0':return
            if code in ('1','2','3'):
                text=input(('拖入 sheet.json 或 practice.npz' if code=='2' else '拖入你有权使用的单人吉他录音')+'，按回车 > ').strip().strip('"')
                if not text:continue
                path=Path(text)
                if code=='1':
                    print('推荐一段清晰的独奏，适合 8–30 秒的短句。多把吉他或人声会影响识别。')
                    start=float(input('从第几秒开始，直接回车从头 > ') or 0.)
                    length=input('取几秒，直接回车取到结尾，最长 600 秒 > ').strip()
                    practice(path,start=start,length=float(length) if length else None)
                elif code=='2':repeat(path)
                else:stage_file(path,feel,float(input('停下之后继续独奏几秒，直接回车跟停 > ') or 0.))
            elif code=='4':check()
            elif code in ('5','6'):
                print('请戴有线耳机，先调低音量。只输出 AI 的声音，结束时按回车。')
                if code=='6':print('先演奏几小节，再停约两秒。重新拨弦可拿回主奏。')
                if input('输入 1 打开声卡，回车取消 > ').strip()=='1':
                    live(feel,code=='6',device,channel,gain,extra)
            elif code=='7':
                feel={'1':'natural','2':'fingerstyle','3':'rhythm'}.get(
                    input('1 自然    2 指弹    3 节奏    回车保持 > ').strip(),feel)
            elif code=='8':
                d,c=choose_device()
                level=int(input('音量 1–100，回车保持 > ').strip() or round(gain*100))
                if c<1 or not 1<=level<=100:raise ValueError('请检查输入通道或音量。')
                device,channel,gain=d,c,level/100.
            elif code=='9':extra=1-extra
        except (KeyboardInterrupt,EOFError):return
        except Exception as exc:print('本轮未完成。',exc)


def main():
    parser=argparse.ArgumentParser()
    g=parser.add_mutually_exclusive_group()
    g.add_argument('--file',type=Path,help='离线扒谱和重弹')
    g.add_argument('--retake',type=Path,help='sheet.json 或 practice.npz')
    g.add_argument('--duet',type=Path,help='独立合奏，不进行逐段拟合')
    g.add_argument('--check',action='store_true')
    parser.add_argument('--start',type=float,default=0.)
    parser.add_argument('--length',type=float)
    parser.add_argument('--rounds',type=int,default=PASSES)
    parser.add_argument('--seconds',type=float,default=0.)
    parser.add_argument('--style',choices=list(NAMES),default='natural')
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    try:
        if a.check:check()
        elif a.file:practice(a.file,a.out,a.start,a.length,a.rounds)
        elif a.retake:repeat(a.retake,a.out)
        elif a.duet:stage_file(a.duet,a.style,a.seconds,a.out)
        else:menu()
    except (ValueError,RuntimeError,OSError) as exc:
        print('本轮未完成。',exc,file=sys.stderr)
        return 1
    return 0

if __name__=='__main__':sys.exit(main())
