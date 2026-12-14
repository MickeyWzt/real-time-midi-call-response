"""Fetch published CC BY 4.0 GuitarSet v1.1 archives with range validation and MD5."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import threading
import time

import requests

ROOT = Path(__file__).resolve().parents[1] / 'data' / 'raw'
ARCHIVES = {
    'annotation': (39132574, 'b39b78e63d3446f2e54ddb7a54df9b10'),
    'audio_mono-mic': (656927981, '275966d6610ac34999b58426beb119c3'),
    'audio_hex-pickup_debleeded': (3607349578, 'c31d97279464c9a67e640cb9061fb0c6'),
}
STATE = threading.local()


def download(name: str, proxy: str | None, jobs: int, chunk_size: int):
    size, md5 = ARCHIVES[name]
    target = ROOT / (name + '.zip')
    ROOT.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open('rb') as f:
            if hashlib.file_digest(f, 'md5').hexdigest() != md5:
                raise ValueError(f'Bad MD5 in existing {target}')
        return
    chunks = ROOT / (name + '.parts')
    chunks.mkdir(exist_ok=True)
    urls = [
        f'https://zenodo.org/api/records/3371780/files/{target.name}/content',
        f'https://zenodo.org/records/3371780/files/{target.name}?download=1',
        f'https://zenodo.org/records/3371780/files/{target.name}',
    ]

    def part(i):
        begin, end = i, min(size, i + chunk_size)
        path = chunks / f'{i:012d}'
        if path.is_file() and path.stat().st_size == end - begin:
            return path
        if not hasattr(STATE, 'session'):
            STATE.session = requests.Session()
            if proxy:
                STATE.session.trust_env = False
                STATE.session.proxies['https'] = proxy
        for attempt in range(9):
            try:
                with STATE.session.get(urls[attempt % len(urls)], stream=True,
                                       headers={'Range': f'bytes={begin}-{end-1}', 'Accept-Encoding': 'identity'},
                                       timeout=(8, 42)) as r:
                    expected = f'bytes {begin}-{end-1}/{size}'
                    if r.status_code == 206 and r.headers.get('Content-Range') == expected:
                        data = r.content
                        if len(data) == end - begin:
                            path.write_bytes(data)
                            return path
                    err = f"{r.status_code} {r.headers.get('Content-Range')}"
                    retry = min(90, int(r.headers.get('Retry-After', '0')))
            except (requests.RequestException, ValueError) as exc:
                err, retry = str(exc), 0
            print(target.name, begin, 'retry', attempt+1, err[:170], flush=True)
            time.sleep(max(retry, min(1.5**attempt, 18)))
        raise RuntimeError(f'Could not fetch {target.name} byte {begin}')

    starts = range(0, size, chunk_size)
    print(target.name, len(starts), 'parts', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        paths = []
        for path in pool.map(part, starts):
            paths.append(path)
            if len(paths) % 8 == 0:
                print(name, len(paths), '/', len(starts), flush=True)
    digest = hashlib.md5()
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as writer:
        for path in paths:
            block = path.read_bytes()
            digest.update(block)
            writer.write(block)
    if digest.hexdigest() != md5:
        raise ValueError(f'MD5 mismatch for {target}')
    os.replace(tmp, target)
    for path in paths:
        path.unlink()
    print(target.name, 'verified', md5, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', nargs='*', default=['annotation', 'audio_mono-mic'])
    parser.add_argument('--proxy')
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--chunk-size', type=int, default=4_000_000)
    args = parser.parse_args()
    for source in args.archives:
        download(source, args.proxy, args.jobs, args.chunk_size)
