"""Build a single architecture-selecting Mac ZIP from verified binary wheels and data."""
import hashlib,json,os,stat,sys,time,urllib.request,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
NAME="Fuyin-Guitar-V2-Mac"
SCRIPT="启动浮音吉他.command"


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def get(item,cache):
    path=cache/item['sha256']
    if path.is_file() and digest(path)==item['sha256']:
        return path
    assert item['url'].startswith(('https://github.com/astral-sh/','https://files.pythonhosted.org/'))
    for i in range(3):
        try:
            with urllib.request.urlopen(item['url'],timeout=80) as stream:
                if not stream.geturl().startswith('https://'):raise ValueError('non-HTTPS redirect')
                data=stream.read(item['size']+1)
            if len(data)!=item['size'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
                raise ValueError('checksum mismatch: '+item['file'])
            path.write_bytes(data)
            return path
        except OSError:
            if i==2:raise
            time.sleep(2**(i+1))


def build(data,cache):
    index=json.loads((ROOT/'assets.json').read_bytes())
    if digest(data)!=index['zip_sha256']:raise ValueError('asset archive hash')
    deps=json.loads((ROOT/'mac-lock.json').read_bytes())
    cache.mkdir(parents=True,exist_ok=True)
    archive=Path(NAME+'.zip')
    prefix=NAME
    def contents(name):
        data=(ROOT/name).read_bytes()
        return data if name.endswith('.npz') else data.replace(b'\r\n',b'\n')
    def add(key,body,executable=False):
        assert not key.startswith('/') and '..' not in Path(key).parts
        entry=zipfile.ZipInfo(prefix+'/'+key,(2026,12,17,0,0,0))
        entry.create_system=3
        entry.external_attr=(stat.S_IFREG|(0o755 if executable else 0o644))<<16
        plain=key.endswith(('.guitar','.whl','.tar.gz','.npz'))
        dest.writestr(entry,body,compress_type=zipfile.ZIP_STORED if plain else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(data) as src, zipfile.ZipFile(archive,'x') as dest:
        assert set(src.namelist())==set(index['files'])
        for key,(sha,n) in index['files'].items():
            blob=src.read(key)
            assert len(blob)==n and hashlib.sha256(blob).hexdigest()==sha,key
            add(key,blob)
        paths=['launch.py','check_install.py',SCRIPT,'README.md','先读我.txt','THIRD_PARTY.md','Meta-CC0.txt',
               'examples/SOURCES.md','examples/Klangio-LICENSE.txt','assets.json','additional-models.json','mac-lock.json','LICENSE']
        paths.extend(p.relative_to(ROOT).as_posix() for p in sorted((ROOT/'studio').glob('*.py')))
        paths.extend('ui/'+name for name in ['graphics.js','studio.js','index.html','studio.css'])
        for name,expected in json.loads((ROOT/'additional-models.json').read_bytes()).items():
            assert name in ('studio/lead_harmony_1.npz','studio/personal_response_1.npz')
            assert digest(ROOT/name)==expected
            paths.append(name)
        for name in paths:
            add(name,contents(name),name==SCRIPT)
        for arch,items in deps.items():
            directory='support/'+arch+'/'
            pins=[]
            for lib,spec in items.items():
                add(directory+spec['file'],get(spec,cache).read_bytes())
                if lib!='runtime':
                    pins.append(lib+'=='+spec['version']+' --hash=sha256:'+spec['sha256'])
            add(directory+'runtime.sha256',(items['runtime']['sha256']+'  python.tar.gz\n').encode())
            add(directory+'requirements.lock',('\n'.join(pins)+'\n').encode())
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        assert z.testzip() is None
        assert z.getinfo(NAME+'/'+SCRIPT).external_attr>>16 & 0o111
    print(archive, archive.stat().st_size,digest(archive),flush=True)
    update=Path("Fuyin-Guitar-V2-Final-Update.zip")
    prefix=update.stem
    with zipfile.ZipFile(update,'x') as dest:
        for name in paths:
            if not name.startswith('examples/'):
                add(name,contents(name),name==SCRIPT)
        add('update-from-preview-1.txt','将整个更新目录放进上次解压的 Fuyin-Guitar-V2-Mac 内，双击本目录的启动文件。保留上层目录的音源和运行环境。'.encode())
    with zipfile.ZipFile(update) as z:
        assert z.testzip() is None
        assert z.getinfo(prefix+'/'+SCRIPT).external_attr>>16 & 0o111
    print(update,update.stat().st_size,digest(update),flush=True)


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
