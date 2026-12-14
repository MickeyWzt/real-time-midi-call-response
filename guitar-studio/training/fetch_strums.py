"""Download only annotated WAV pairs and labels, verifying each published Git blob."""
from pathlib import Path
import argparse
import concurrent.futures
import hashlib
import json
import threading
import time

import requests

REPO = "Klangio/guitar-strumming-transcription"
TREE = "929e403f3256b055c1eea27064ae39f36905359e"
ROOT = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT = ROOT / "strums"
LOCAL = threading.local()


def get_session():
    if not hasattr(LOCAL, "s"):
        LOCAL.s = requests.Session()
        if args.proxy:
            LOCAL.s.trust_env = False
            LOCAL.s.proxies['https'] = args.proxy
    return LOCAL.s


def verify(data, info):
    prefix = f"blob {len(data)}\0".encode()
    return len(data) == info["size"] and hashlib.sha1(prefix + data).hexdigest() == info["sha"]


def fetch(info):
    path = info["path"]
    dst = OUT / Path(path).name
    if dst.is_file() and verify(dst.read_bytes(), info):
        return dst.name
    for i in range(6):
        ref = (TREE, "main")[i % 2]
        try:
            r = get_session().get(f"https://raw.githubusercontent.com/{REPO}/{ref}/{path}", timeout=(10, 45))
            if r.ok and verify(r.content, info):
                dst.write_bytes(r.content)
                return dst.name
            print(dst.name, "retry", i, r.status_code, flush=True)
        except requests.RequestException as exc:
            print(dst.name, "retry", i, str(exc)[:115], flush=True)
        time.sleep(min(18, 2**i))
    return "failed: " + dst.name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    src = ROOT / "klangio.json"
    if not src.is_file():
        r = get_session().get(f"https://api.github.com/repos/{REPO}/git/trees/{TREE}?recursive=1", timeout=30)
        r.raise_for_status()
        src.write_bytes(r.content)
    tree = json.loads(src.read_bytes())
    if tree["sha"] != TREE or tree.get("truncated"):
        raise ValueError("unexpected dataset revision")
    entries = [i for i in tree['tree'] if i['path'].startswith("dataset/klangio-gst-mm-2025/")
               and i['path'].endswith((".strums", ".wav"))]
    files = [i for i in entries if i['path'].endswith(".strums")]
    stems = {i['path'].split(".")[0] for i in files}
    files += [i for i in entries if i['path'].rsplit("_", 1)[0] in stems and i["path"].endswith(".wav")]
    print("items", len(files), "MB", sum(v["size"] for v in files) // 1_000_000, flush=True)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for i, name in enumerate(pool.map(fetch, files), 1):
            if name.startswith("failed"):
                errors.append(name)
            if i % 10 == 0:
                print("downloaded", i, name, flush=True)
    if errors:
        raise RuntimeError(errors)
    print("verified", len(files))
