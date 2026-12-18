"""Build a file:// listening room. Everything is local; the player does not fetch datasets."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from .paths import LISTEN

TRACKS = [
    ("换位合奏", "③  尼龙弦", "05-nylon",
     "真人先弹和弦，约 11 秒改弹旋律，23 秒回到伴奏。留意 AI 何时退到低音区。真人轨由同一位琴手的两条录音交替组成。",
     ["合奏","只听 AI","只听真人","上一版"],[11.43,22.86,34.28],"两次训练后的合奏"),
    ("古典二重奏", "③  尼龙弦", "09-duet",
     "只给 AI 听一条连续的古典吉他分轨。另一声部由 AI 逐拍生成。可以切到「只听 AI」，听它在哪里留下空拍。",
     ["合奏","只听 AI","只听真人"],[],"连续真人分轨"),
    ("扫弦伴奏", "②  拱面吉他", "12-sweep",
     "真人一直弹独奏，AI 用同一把拱面吉他伴奏。每次拨过三根或四根弦，扫弦内部的时间差来自真人动作。",
     ["合奏","只听 AI","只听真人","上一版"],[],"扫弦模式"),
    ("钢弦合奏", "①  钢弦", "07-bossa",
     "这里把主奏和伴奏各交还给对方两次。真人轨从两次录音切换而来。钢弦在整段保持不变。",
     ["合奏","只听 AI","只听真人"],[8.07,16.13,24.20],"分段换位"),
    ("同一开头，三种走向", "③  尼龙弦", "fork-continue",
     "前 10 秒的输入相同。此后真人继续弹和弦、换成独奏或停下。切换版本时保留进度，建议从第 8 秒开始听。",
     ["继续伴奏","改弹独奏","停下来"],[10.],"条件对照"),
    ("三把琴，同一份谱", "音源对照", "guitar-3",
     "同一段人工编写的演奏，三把琴的音高、力度和逐弦接触时刻都相同。这里可以单独比较音源，约 8 秒进入扫弦。",
     ["③ 尼龙弦","① 钢弦","② 拱面"],[7.94],"同谱试听")
]


def build():
    groups = []
    for title,guitar,stem,desc,labels,marks,tag in TRACKS:
        names = [stem,stem+'-ai',stem+'-human','08-sweep' if stem=='12-sweep' else '03-ballad'][:len(labels)]
        if stem.startswith('fork'):
            names = [stem,'fork-change','fork-stop']
        if stem.startswith('guitar'):
            names = [stem,'guitar-1','guitar-2']
        lengths = []
        variants = []
        for name,label in zip(names,labels):
            y,sr = sf.read(LISTEN/(name+'.wav'),dtype='float32')
            if y.ndim!=2 or y.shape[1]!=2 or not np.array_equal(y[:,0],y[:,1]):
                raise ValueError(f'{name}: expected identical left and right channels')
            n = 172
            levels = np.sqrt((y[:len(y)//n*n].reshape(n,-1)**2).mean(1))
            heights = np.rint(94*(levels/max(.001,levels.max()))**.55).astype(int).tolist()
            lengths.append(len(y)/sr)
            variants.append(dict(file=name+'.wav',label=label,wave=heights))
        assert max(lengths)==min(lengths)
        groups.append(dict(title=title,kind=guitar,desc=desc,tag=tag,marks=marks,length=lengths[0],variants=variants))
    page = Path(__file__).with_name('player.html').read_text(encoding='utf8')
    page = page.replace('/*TRACKS*/[]',json.dumps(groups,ensure_ascii=False))
    (LISTEN/'index.html').write_text(page,encoding='utf8')
    (LISTEN/'credits.txt').write_bytes((Path(__file__).resolve().parents[1]/'credits.txt').read_bytes())
    print(len(groups),'sections',sum(len(g['variants']) for g in groups),'versions')


if __name__=='__main__':
    build()
