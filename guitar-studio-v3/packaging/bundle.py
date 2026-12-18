"""Assemble from verified V1 Windows or V2 Mac runtimes. No project directory traversal."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import stat
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WIN = 'Fuyin-Guitar-V3-Windows-x64'
MAC = 'Fuyin-Guitar-V3-Mac'
ALBUM = 'Fuyin-Guitar-V3-Listen'
V1 = '76bba4519aa1b949529fa04a991ad11bc00759d263a88f1977e9d3e126eb567e'
V2 = '48f0e500157bd63dc58f9cfae4ac6235daf08e02383bff8deb60117e7536c4d1'
FILES = ['LICENSE','credits.txt','reports/samples.json','examples/duo.flac',
         'assets/Shinyguitar-LICENSE.txt','assets/nylon.guitar','assets/steel.guitar','assets/archtop.npz',
         'models/partner.npz','models/phrase.npz','models/brush.json','models/hands.npz']
FILES += ['fy/'+name+'.py' for name in
          '__init__ cpu bank ear hands instrument jam live music paths portable rhythm'.split()]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def build(folder,target,source=None,windows=None,expected=None):
    if target in (WIN,MAC) and sha(source)!=(V1 if target==WIN else V2):
        raise ValueError('runtime archive changed')
    if target==MAC and (not expected or sha(windows)!=expected):
        raise ValueError('Windows package digest')
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/(target+'.zip')
    hashes = {}
    with zipfile.ZipFile(path,'x') as dst:
        def add(name,data,execute=False):
            if name in hashes or name.startswith('/') or '..' in Path(name).parts:
                raise ValueError(name)
            hashes[name] = hashlib.sha256(data).hexdigest()
            entry = zipfile.ZipInfo(target+'/'+name,(2026,12,18,0,0,0))
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG|(0o755 if execute else 0o644))<<16
            plain = name.endswith(('.guitar','.whl','.tar.gz','.flac'))
            dst.writestr(entry,data,compress_type=zipfile.ZIP_STORED if plain else zipfile.ZIP_DEFLATED,compresslevel=4)
        if target==ALBUM:
            page = (ROOT/'listen/index.html').read_text(encoding='utf8')
            names = re.findall(r'"file": "([a-z0-9-]+\.wav)"',page)
            if len(names)!=20 or len(set(names))!=20:
                raise ValueError('Unexpected listening room list')
            for name in ['index.html','credits.txt']+names:
                add(name,(ROOT/'listen'/name).read_bytes())
            add('README.txt','请完整解压，在浏览器里打开 index.html。共六组，可在相同时间切换音轨。'.encode('utf-8-sig'))
        elif target==WIN:
            for name in FILES:
                add(name,(ROOT/name).read_bytes())
            add('README.txt',(ROOT/'packaging/README.txt').read_text(encoding='utf8').encode('utf-8-sig'))
            add('启动浮音吉他.cmd',(ROOT/'packaging/Start.cmd').read_text(encoding='utf8').replace('\n','\r\n').encode())
            with zipfile.ZipFile(source) as old:
                prefix = '浮音吉他/guitar-studio/runtime/'
                for name in sorted(old.namelist()):
                    if name.startswith(prefix) and not name.endswith('/'):
                        add('runtime/'+name[len(prefix):],old.read(name))
            if 'runtime/python.exe' not in hashes:
                raise ValueError('missing Python')
        else:
            # Reuse only the qualified data files from Windows. Ship the current
            # implementation and documentation from the checked-out revision.
            with zipfile.ZipFile(windows) as win:
                for name in FILES:
                    if name.startswith('fy/') or name in ('credits.txt','LICENSE'):
                        add(name,(ROOT/name).read_bytes())
                    else:
                        add(name,win.read(WIN+'/'+name))
            add('README.txt',(ROOT/'packaging/README.txt').read_text(encoding='utf8').encode('utf-8-sig'))
            print('Shared application and data digest:', hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest())
            add('启动浮音吉他.command',(ROOT/'packaging/Start.command').read_text(encoding='utf8').encode(),True)
            add('mac.py',(ROOT/'packaging/mac.py').read_bytes())
            with zipfile.ZipFile(source) as old:
                prefix='Fuyin-Guitar-V2-Mac/'
                for name in sorted(old.namelist()):
                    if name.startswith(prefix+'support/') and not name.endswith('/'):
                        add(name[len(prefix):],old.read(name))
            for chip in ['arm64','x86_64']:
                if 'support/'+chip+'/python.tar.gz' not in hashes:
                    raise ValueError(chip)
        add('SHA256.json',json.dumps(hashes,ensure_ascii=False,indent=1).encode())
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(hashes)
    print(path.name,path.stat().st_size,sha(path),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('target',choices=['win','mac','listen'])
    p.add_argument('--out',type=Path,default=Path.cwd())
    p.add_argument('--runtime',type=Path)
    p.add_argument('--windows',type=Path)
    p.add_argument('--sha')
    args = p.parse_args()
    build(args.out,dict(win=WIN,mac=MAC,listen=ALBUM)[args.target],args.runtime,args.windows,args.sha)
