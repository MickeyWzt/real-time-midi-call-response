"""A readable tab and a time-preserving MIDI export for the local musician."""
from __future__ import annotations
import csv,json,struct
import numpy as np
from dataclasses import asdict
from fy.instrument import OPEN
from .catalog import Note,Score
from duo_lab.tech.examples import write_json

NAMES='C C# D D# E F F# G G# A A# B'.split()

def load_tab(path):
    doc=json.loads(path.read_bytes())
    if set(doc)!={'length','beat','origin','notes'}:raise ValueError('请使用本程序导出的 sheet.json。')
    tab=Score(float(doc['length']),float(doc['beat']),float(doc['origin']),
              tuple(Note(**q) for q in doc['notes']))
    if not (.49<=tab.length<=600 and .12<tab.beat<2. and np.isfinite(tab.origin)
            and 1<=len(tab.notes)<=40000):
        raise ValueError('谱面长度或节拍不正确。')
    last=0.
    for n in tab.notes:
        if not (type(n.string) is int and type(n.pitch) is int and 0<=n.string<=5 and
                OPEN[n.string]<=n.pitch<=OPEN[n.string]+20 and last<=n.time<tab.length
                and .025<=n.hold<=2.4):raise ValueError('音高、弦号或时间无效。')
        last=n.time
    return tab


def variable(x):
    v=[x&127]
    while x>127:
        x>>=7
        v.append(128|(x&127))
    return bytes(v[::-1])


def midi(tab):
    # 500 ticks per quarter at 120 bpm = 1 ms ticks. The estimated beat is
    # deliberately not used for quantizing. One channel per string.
    messages=[]
    for s in range(6):messages.append((0,-1,bytes([0xc0+s,24])))
    next_time=[round(tab.length*1000)]*6
    for n in reversed(tab.notes):
        i=round(n.time*1000)
        stop=min(round((n.time+n.hold)*1000),next_time[n.string])
        if stop<=i:continue
        messages.append((i,1,bytes([0x90+n.string,n.pitch,80])))
        messages.append((stop,0,bytes([0x80+n.string,n.pitch,0])))
        next_time[n.string]=i
    track=bytearray(b'\x00\xff\x51\x03\x07\xa1\x20')
    last=0
    for t,priority,msg in sorted(messages):
        track.extend(variable(t-last))
        track.extend(msg)
        last=t
    track.extend(variable(max(0,round(tab.length*1000)-last)))
    track.extend(b'\xff\x2f\x00')
    return b'MThd'+struct.pack('>IHHH',6,0,1,500)+b'MTrk'+struct.pack('>I',len(track))+track


def export(folder,tab,events,moves):
    # sheet.json is the only file required for a blind retake.
    write_json(folder/'sheet.json',asdict(tab))
    (folder/'notes.mid').write_bytes(midi(tab))
    probabilities={(n[0],n[1]):n[3] for n in events}
    with (folder/'notes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(('起音秒','时长秒','MIDI','音名','估计弦号','品位','检出分数','AI 选择的动作'))
        for v,m in zip(tab.notes,moves,strict=True):
            w.writerow((round(v.time,6),round(v.hold,6),v.pitch,NAMES[v.pitch%12]+str(v.pitch//12-1),
                        6-v.string,v.pitch-OPEN[v.string],round(probabilities[v.time,v.pitch],5),m.kind))
