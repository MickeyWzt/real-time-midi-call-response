"""Re-use or retrieve the exact individual pickups and chord/scale recordings.

Run without flags for offline verification of existing input files. Downloads
are opt-in. A conflicting existing recording is never replaced.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
import requests

from .corpus import ROOT

INDEX=json.loads(Path(__file__).with_name('supplement.json').read_bytes())
CACHE=ROOT.parent/'tmp'


def target(item):
    p=CACHE/item['path']
    if not p.resolve().is_relative_to(CACHE.resolve()) or p.is_symlink():
        raise ValueError(item['path'])
    return p


def check(blob,item):
    if len(blob)!=item['bytes'] or hashlib.sha256(blob).hexdigest()!=item['sha256']:
        raise ValueError('Unexpected file contents: '+item['path'])


def get(url,proxy,params=None):
    for attempt in range(4):
        try:
            with requests.Session() as client:
                if proxy:
                    client.trust_env=False
                    client.proxies['https']=proxy
                res=client.get(url,timeout=(10,45),params=params)
                res.raise_for_status()
                return res
        except requests.RequestException:
            time.sleep(1+attempt)
    raise RuntimeError('Could not fetch the selected audio release')


def acquire(item,urls,proxy):
    key=item['kind']
    repo,revision=INDEX[key]
    source=item['source']
    if key=='egfx':
        url=urls[source]
        if revision not in url:
            raise ValueError('EGFxSet row points at a different revision')
    else:
        url=f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(source)}?download=true'
    blob=get(url,proxy).content
    check(blob,item)
    dst=target(item)
    dst.parent.mkdir(parents=True,exist_ok=True)
    with dst.open('xb') as fp:
        fp.write(blob)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download',action='store_true')
    p.add_argument('--proxy')
    p.add_argument('--with-acoustic',action='store_true',help='also fetch the 42 development clips used by check_voice')
    args=p.parse_args()
    items=[v for v in INDEX['files'] if args.with_acoustic or v['kind']!='acoustic']
    missing=[]
    for v in items:
        dst=target(v)
        if dst.exists():
            check(dst.read_bytes(),v)
        else:
            missing.append(v)
    if missing and not args.download:
        raise SystemExit(f'{len(missing)} missing files, use --download to retrieve them')
    urls={}
    if any(v['kind']=='egfx' for v in missing):
        for offset in range(1380,2070,100):
            res=get('https://datasets-server.huggingface.co/rows',args.proxy,
                    dict(dataset=INDEX['egfx'][0],config='default',split='train',offset=offset,length=min(100,2070-offset)))
            for elem in res.json()['rows']:
                row=elem['row']
                if row['effect']=='Clean':
                    urls[row['track_id']]=row['audio'][0]['src']
    if missing:
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda m:acquire(m,urls,args.proxy),missing))
    for bank in ('egfx-clean','egfx-check'):
        folder=CACHE/'guitar-validation'/bank
        rows=[dict(file=target(v).name,source=v['source'],note=v['note'],rate=v['rate'])
              for v in items if v['kind']=='egfx' and target(v).parent==folder]
        f=folder/'manifest.json'
        if f.is_file():
            if json.loads(f.read_bytes())!=rows:
                raise ValueError('Existing manifest does not match the recorded bank')
        elif args.download:
            with f.open('x',encoding='utf-8') as stream:
                json.dump(rows,stream,indent=2)
        else:
            raise FileNotFoundError(f)
    print('Verified',len(items),'audio or annotation files, including',len(missing),'new downloads')


if __name__=='__main__':
    main()
