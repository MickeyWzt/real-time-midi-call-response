"""Local piano launcher. Read one verified AMT file and serve only the built UI."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import struct
import sys
import time
from urllib.parse import urlsplit
import webbrowser

HERE = Path(__file__).resolve().parents[1]
CLIENT = HERE / "dist"
MANIFEST = json.loads((HERE / "src/model/manifest.json").read_bytes())
HOST = "127.0.0.1"


def candidates(project: Path, home: Path, env):
    hub = "models--" + MANIFEST["modelId"].replace("/", "--")
    local = project / "hf_cache"
    roots = [local / "hub", local, HERE.parent / "hf_cache/hub", project.parent / "hf_cache/hub"]
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        if env.get(key):
            roots.append(Path(env[key]))
    hf_root = Path(env["HF_HOME"]) if env.get("HF_HOME") else home / ".cache/huggingface"
    roots.extend([hf_root / "hub", home / ".cache/huggingface/hub"])
    if env.get("XDG_CACHE_HOME"):
        roots.append(Path(env["XDG_CACHE_HOME"]) / "huggingface/hub")
    if env.get("LOCALAPPDATA"):
        roots.append(Path(env["LOCALAPPDATA"]) / "huggingface/hub")
    for root in dict.fromkeys(roots):
        yield root / hub / "snapshots" / MANIFEST["revision"] / "pytorch_model.bin"
        yield root / hub / "blobs" / MANIFEST["sha256"]
    for folder in (HERE / "original", HERE, project / "original", project, project / "model_weights", project / "models", project / "downloads", home / "Downloads"):
        yield folder / "pytorch_model.bin"


def find_model(paths):
    seen = set()
    for path in paths:
        try:
            actual = path.resolve(strict=True)
            if actual in seen or not actual.is_file() or actual.stat().st_size != MANIFEST["size"]:
                continue
            seen.add(actual)
            with actual.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest == MANIFEST["sha256"]:
                return actual
        except (OSError, RuntimeError):
            continue
    return None


class Player(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 12

    def log_message(self, *args):
        pass

    def reply(self, data: bytes, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except ConnectionError:
                self.close_connection = True

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'; connect-src 'self'; object-src 'none'; base-uri 'none'")
        super().end_headers()

    def do_GET(self):
        host = f"{HOST}:{self.server.server_port}"
        path = urlsplit(self.path).path
        navigation = path in ("/", "/index.html") and self.headers.get("Sec-Fetch-Mode") == "navigate"
        if (self.headers.get("Host") != host or
                self.headers.get("Origin") not in (None, "http://" + host) or
                (not navigation and self.headers.get("Sec-Fetch-Site") not in (None, "none", "same-origin"))):
            self.reply(b"{}", status=403)
            return
        self.server.last_access = time.monotonic()
        if path in ("/", "/index.html"):
            marker = f'<meta name="mfp-local-weights" content="{MANIFEST["sha256"]}">'
            if self.server.gpu is not None:
                marker += '<meta name="mfp-local-device" content="cuda">'
            html = (CLIENT / "index.html").read_text(encoding="utf-8").replace("</head>", marker + "</head>")
            self.reply(html.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/engine":
            variants = ["original", "jazz", "crd"]
            if self.server.live:
                variants.append("peer")
            self.reply(json.dumps(dict(engine="browser_amt", status="on_device", storage="disk",
                                       default_variant="peer" if self.server.live else "crd",
                                       variants=variants)).encode())
            return
        match = re.fullmatch(r"/api/local-weights/([0-9]{1,2})", path)
        if match:
            part = int(match.group(1))
            if part >= len(MANIFEST["chunks"]):
                self.reply(b"{}", status=404)
                return
            try:
                with self.server.model.open("rb") as f:
                    f.seek(part * MANIFEST["chunkSize"])
                    data = f.read(MANIFEST["chunkSize"])
            except OSError:
                self.reply(b"{}", status=410)
                return
            if hashlib.sha256(data).hexdigest() != MANIFEST["chunks"][part]:
                self.reply(b"{}", status=409)
                return
            self.reply(data, "application/octet-stream")
            return
        if re.fullmatch(r"/(assets|model|piano/grand)/[a-zA-Z0-9._-]+", path):
            target = (CLIENT / path[1:]).resolve()
            if target.is_relative_to(CLIENT.resolve()) and target.is_file():
                kind = {".js":"text/javascript", ".mjs":"text/javascript",".wasm":"application/wasm",
                        ".css":"text/css", ".txt":"text/plain; charset=utf-8"}.get(target.suffix, "application/octet-stream")
                self.reply(target.read_bytes(), kind)
                return
        self.reply(b"{}", status=404)

    do_HEAD = do_GET

    def do_POST(self):
        # Only the local player's worker may send bounded token prefixes.
        # Cross-origin requests and external hosts have no route to this API.
        host=f"{HOST}:{self.server.server_port}"
        if (self.path!="/api/local-logits" or self.headers.get("Host")!=host
                or self.headers.get("Origin")!="http://"+host
                or self.headers.get("Sec-Fetch-Site") not in (None,"same-origin")
                or self.headers.get("Content-Type")!="application/octet-stream"
                or self.headers.get("Transfer-Encoding") or self.server.gpu is None):
            self.close_connection=True
            self.reply(b"{}",status=403)
            return
        length=self.headers.get("Content-Length","")
        if not re.fullmatch(r"[0-9]{1,4}",length) or not 6<=int(length)<=2052 or int(length)%2:
            self.close_connection=True
            self.reply(b"{}",status=400)
            return
        data=self.rfile.read(int(length))
        try:
            variant,reset,*tokens=struct.unpack(f"<{int(length)//2}H",data)
            output=self.server.gpu.predict(variant,tokens,reset)
        except (ValueError,struct.error):
            self.reply(b"{}",status=400)
            return
        except RuntimeError:
            self.reply(b"{}",status=503)
            return
        self.server.last_access=time.monotonic()
        try:
            self.reply(output,"application/octet-stream")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection=True


def main(*, live=False):
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--no-browser",action="store_true")
    p.add_argument("--cpu-only",action="store_true")
    p.add_argument("--port",type=int,default=4195)
    p.add_argument("--idle-seconds",type=int,default=0)
    args=p.parse_args()
    project = HERE.parents[2] if HERE.name == "browser" else HERE
    print("正在自动查找并校验钢琴模型…",flush=True)
    model = find_model(candidates(project, Path.home(), os.environ))
    if model is None:
        print("没有找到与当前版本匹配的底模。已停止启动，不会自动下载。", file=sys.stderr)
        return 1
    if not (CLIENT / "index.html").is_file():
        print("本地网页还未构建，请先在网站目录中运行 npm run build。", file=sys.stderr)
        return 1
    names = "特调版、CRD V9、爵士和原版" if live else "原版、爵士和 CRD"
    print(f"底模校验通过。{names}均可用。", flush=True)
    if args.check:
        return 0
    try:
        server = ThreadingHTTPServer((HOST, args.port), Player)
    except OSError:
        server = ThreadingHTTPServer((HOST, 0), Player)
    with server:
        server.model = model
        server.live = live
        server.gpu = None
        if not args.cpu_only:
            try:
                import local_gpu
                server.gpu = local_gpu.create(project, model, MANIFEST["sha256"], live=live)
            except Exception as exc:
                print("本机加速不可用，使用浏览器推理。", type(exc).__name__, flush=True)
        print("本机 GPU 加速已就绪。" if server.gpu else "使用浏览器推理。",flush=True)
        url = f"http://{HOST}:{server.server_port}/"
        print(f"Music Dialogue Piano  {url}\n演奏时请保留此窗口。关闭窗口即可停止本机服务。", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            if args.idle_seconds > 0:
                server.timeout = 3
                server.last_access = time.monotonic()
                while time.monotonic() - server.last_access < args.idle_seconds:
                    server.handle_request()
            else:
                server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
