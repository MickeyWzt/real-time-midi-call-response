"""Bundled royalty-attributed examples. Training corpora are not needed to play."""
from pathlib import Path
import json
import soundfile as sf

BASE=Path(__file__).resolve().parents[1]/'examples'
CATALOG=[
    ('acoustic','木吉他六扫','真琴录音'),
    ('groove','连续扫 G · C · D','真琴录音'),
    ('eight-strokes','交替上下扫','单弦混合'),
    ('bend','推弦与揉弦','真琴录音'),
    ('string-skips','跨弦接 Em','单弦混合'),
    ('electric','电吉他三和弦','真琴录音'),
    ('fingerstyle','木吉他旋律','真琴录音'),
    ('double','双音推弦','单弦混合'),
    ('triple','三弦中的推弦','单弦混合'),
    ('rapid','快速扫弦','单弦混合'),
    ('drive','带效果电吉他','效果器录音'),
]


def catalog():
    return [dict(id=k,title=n,type=t,legacy=(BASE/k/'legacy.wav').is_file()) for k,n,t in CATALOG
            if (BASE/k/'input.wav').is_file()]


def sample(key):
    item=next((item for item in catalog() if item['id']==key),None)
    if item is None:
        raise ValueError('未找到示例。')
    x,sr=sf.read(BASE/key/'input.wav',dtype='float32')
    old=None
    if item['legacy']:
        old,s=sf.read(BASE/key/'legacy.wav',dtype='float32')
        if sr!=s:
            raise ValueError('示例采样率不一致。')
    return x,sr,old,item['title']
