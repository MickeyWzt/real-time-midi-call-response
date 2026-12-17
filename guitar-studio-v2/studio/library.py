"""Allow-listed public examples and local-only private pairs."""
import json
import soundfile as sf
from .engine import ROOT,read_audio

BASE=ROOT/'examples'
LOCAL=ROOT/'lab/private'
CATALOG=[
    ('groove','连续扫弦','钢弦 · 真人'),
    ('dance','双吉他中的主声部','古典 · 真人'),
    ('fingerstyle','单音旋律','钢弦 · 真人'),
    ('bend','推弦与揉弦','电吉他 · 真人'),
    ('electric','短和弦','电吉他 · 真人'),
    ('drive','过载乐句','效果器采样'),
    ('rapid','快速扫弦','单弦混合'),
    ('double','双弦推音','单弦混合'),
    ('triple','三弦推音','单弦混合'),
    ('string-skips','跨弦接 Em','单弦混合'),
    ('eight-strokes','交替上下扫','单弦混合')]
TERMS=('扫弦换和弦','短句','断奏与停顿','低音动机')

def entries():
    for i,title in enumerate(TERMS,1):
        yield 'room-'+str(i),f'现场 {i:02} · '+title,'电吉他',True,LOCAL/str(i)
    for k,n,t in CATALOG:yield k,n,t,False,BASE/k

def catalog():
    out=[]
    for k,n,t,private,folder in entries():
        f=folder/'input.wav'
        if not f.is_file():continue
        try:
            info=sf.info(f)
            doc=folder/'performance.json'
            old=json.loads(doc.read_bytes()) if doc.is_file() else {}
            out.append(dict(id=k,title=n,type=t,local=private,seconds=round(info.duration,2),
                            mode=old.get('mode','answer'),seed=int(old.get('seed',0)),
                            legacy=(folder/'reply.wav').is_file()))
        except (ValueError,OSError,RuntimeError):continue
    return out

def sample(key):
    for k,title,_,private,folder in entries():
        if k!=key:continue
        if not (folder/'input.wav').is_file():break
        x,sr=read_audio(folder/'input.wav')
        old=None
        if (folder/'reply.wav').is_file():
            old,s=read_audio(folder/'reply.wav')
            if s!=sr or old.ndim!=x.ndim:
                raise ValueError('示例采样率或声道数不一致。')
        doc=folder/'performance.json'
        data=json.loads(doc.read_bytes()) if doc.is_file() else {}
        return x,sr,old,title,data
    raise ValueError('未找到此录音。')
