"""Check the local app, its public examples, and reply playback files without microphone access."""
import hashlib, io, json, re, sys, tempfile, threading
from pathlib import Path
from urllib.request import Request, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent


def check():
    import numpy as np
    import sounddevice as sd
    import soundfile as sf
    from studio import engine, live, web
    from studio.library import CATALOG
    print("Runtime",sys.version.split()[0],sys.platform,sd.get_portaudio_version()[1],flush=True)
    assets=json.loads((ROOT/"assets.json").read_bytes())["files"]
    assert len(assets)==135
    for path,(expected,size) in assets.items():
        file=ROOT/path
        assert file.stat().st_size==size, path
        with file.open("rb") as fp:
            assert hashlib.file_digest(fp,"sha256").hexdigest()==expected, path
    print("Assets verified", len(assets),flush=True)
    engine.warmup()
    for k,_,_ in CATALOG:
        x,sr=engine.read_audio(ROOT/"examples"/k/"input.wav")
        out=engine.respond(x,sr,completed=True)
        assert np.isfinite(out.reply).all() and .00001<np.max(np.abs(out.reply))<.999,k
        assert len(out.reply)>sr*.07 and len(out.plan.gestures)>0,k
        print(k,len(out.plan.gestures),len(out.reply),flush=True)
    # The endpoint serves the exact WAV played by the user interface.
    opener=build_opener(ProxyHandler({}))
    with tempfile.TemporaryDirectory() as tmp, web.make_server(takes=Path(tmp)) as server:
        address="http://127.0.0.1:%s/"%server.server_port
        worker=threading.Thread(target=server.serve_forever,daemon=True)
        worker.start()
        try:
            def read(path,headers=None,body=None):
                req=Request(address+path,headers=headers or {},data=body)
                with opener.open(req,timeout=80) as f:return f.read()
            html=read("").decode()
            token=re.search(r'name="session" content="([^"]+)"',html).group(1)
            hdr={"X-Guitar-Session":token,"Content-Type":"application/json"}
            samples=json.loads(read("api/init",hdr))["examples"]
            assert len(samples)==11 and not any(s["local"] for s in samples)
            result=json.loads(read("api/sample",hdr,b'{"id":"rapid","mode":"answer"}'))
            x,s=sf.read(io.BytesIO(read("api/audio?track=dialogue&rev="+str(result["revision"]),hdr)))
            assert len(x)>s and np.isfinite(x).all() and np.max(abs(x))>.001
            print("Local UI / WAV OK",len(x),s,flush=True)
        finally:
            server.shutdown()
            worker.join(4)
            server.studio.live.stop()


if __name__ == "__main__":
    check()
