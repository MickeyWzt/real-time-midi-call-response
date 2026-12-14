"""Optional public pedal test material from the EGFxSet mirror, CC BY 4.0."""
from __future__ import annotations
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time

import requests

OUT=Path(__file__).resolve().parents[1]/'data/raw/effects'
REV='6b50483af117fb0f6066e9a844beb0705123674c'
PEDALS={0:'BluesDriver',690:'Chorus',2070:'Digital Delay',3450:'Hall Reverb',5520:'RAT',8280:'TubeScreamer'}


def fetch(url,params=None):
    for i in range(4):
        try:
            with requests.Session() as s:
                if args.proxy:
                    s.trust_env=False
                    s.proxies['https']=args.proxy
                r=s.get(url,params=params,timeout=(7,24))
                r.raise_for_status()
                return r
        except requests.RequestException:
            time.sleep(1+i)
    raise RuntimeError('effect excerpt download failed')


def rows(offset):
    r=fetch('https://datasets-server.huggingface.co/rows',
            dict(dataset='taohu/egfxset',config='default',split='train',offset=offset,length=92))
    items=[]
    for row in r.json()['rows']:
        v=row['row']
        if v['effect']==PEDALS[offset] and v['pickup']=='Bridge' and v['fret'] in (0,3,5,7,10,12) and v['string'] in (1,2,3,4):
            items.append(v)
    return items


def sample(row):
    name=f"{row['effect']}_{row['string']}_{row['fret']}.wav"
    path=OUT/name
    url=row['audio'][0]['src']
    if not path.exists():
        if REV not in url:
            raise ValueError('unexpected EGFxSet revision')
        blob=fetch(url).content
        if blob[:4] not in (b'RIFF',b'fLaC'):
            raise ValueError('Expected lossless audio')
        path.write_bytes(blob)
    return dict(file=name,pitch=row['midi_note'],effect=row['effect'],source=row['track_id'],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--proxy')
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        data=[v for group in pool.map(rows,PEDALS) for v in group]
        print(len(data),'samples',flush=True)
        results=list(pool.map(sample,data))
    (OUT/'manifest.json').write_text(json.dumps(results,indent=2))
    print('verified',len(results))
