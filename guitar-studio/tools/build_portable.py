"""Build an offline x64 package from a checked CPython embed ZIP and local wheels.

Run only with this project's isolated Windows environment. Nothing is installed
on the system. The packaging list deliberately excludes takes, training data,
external model caches and development virtual environments.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import secrets
import sys
import zipfile

BASE = Path(__file__).resolve().parents[1]
INTERPRETER = BASE/'data/python-3.12.10-embed-amd64.zip'
EXPECTED = '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3'
RUNTIME = BASE/'data/windows-x64-runtime'
LAUNCHERS = ('启动吉他.cmd','拖入吉他录音.cmd')
PACKAGES = {'numpy':'2.5.5','scipy':'1.18.1','soundfile':'0.14.0','sounddevice':'0.5.6',
            'cffi':'2.1.1','pycparser':'3.12','typing_extensions':'4.16.0'}
ROOT = 'Music-Dialogue-Guitar'
DEFAULT = BASE.parent/'deliverables'/f'{ROOT}-Windows-x64.zip'
APP = 'guitar-studio'
FILES = ('studio/*.py','models/*.npz','ui/*.css','ui/*.js','ui/*.html','examples/pedals.wav',
         'examples/*/*.wav','examples/*/performance.json','examples/*.md','examples/*.txt',
         'tests/test_*.py','reports/*.json','reports/*.md','README.md','THIRD_PARTY.md')
SKIP = {'reports/techniques_before.json','reports/techniques_noise.json','reports/portable.json'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare():
    if platform.machine() != 'AMD64' or sys.version_info[:3] != (3,12,10):
        raise RuntimeError('Use 64-bit CPython 3.12.10 to build')
    if sha(INTERPRETER.read_bytes()) != EXPECTED:
        raise ValueError('Unexpected embedded Python archive')
    lib = (BASE/'.venv/Lib/site-packages').resolve(strict=True)
    files = {}
    def save(name, blob):
        dest = RUNTIME/name
        if not dest.resolve().is_relative_to(RUNTIME.resolve()) or dest.is_symlink():
            raise ValueError(name)
        if dest.exists():
            if dest.read_bytes()!=blob:
                raise ValueError(f'Different previous content in {dest}')
        else:
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as fd:
                fd.write(blob)
        files[Path(name).as_posix()] = sha(blob)

    with zipfile.ZipFile(INTERPRETER) as archive:
        for row in archive.infolist():
            if not row.is_dir() and row.filename!='python312._pth':
                save(row.filename,archive.read(row))
        # Isolate imports from installed Python, cwd and user site-packages.
        save('python312._pth',b'python312.zip\r\n.\r\nLib\\site-packages\r\n..\r\n')
    for name,version in PACKAGES.items():
        package = metadata.distribution(name)
        if package.version!=version or package.locate_file('').resolve()!=lib:
            raise RuntimeError((name, package.version,package.locate_file('')))
        for file in package.files:
            if '..' in file.parts or '__pycache__' in file.parts or file.suffix in ('.pyc','.whl'):
                continue
            src = file.locate()
            if src.is_symlink() or not src.resolve(strict=True).is_relative_to(lib):
                raise ValueError(str(file))
            data = src.read_bytes()
            if file.hash:
                actual = base64.urlsafe_b64encode(hashlib.new(file.hash.mode,data).digest()).decode().rstrip('=')
                if actual!=file.hash.value:
                    raise ValueError(f'Failed wheel verification for {file}')
            elif file.name!='RECORD':
                raise ValueError(f'Unverified file {file}')
            save(Path('Lib/site-packages')/file,data)
    index = dict(embed_sha256=EXPECTED,python='3.12.10',packages=PACKAGES,files=files)
    (RUNTIME.parent/'runtime-verified.json').write_text(json.dumps(index,indent=1),encoding='utf-8')
    print('Checked runtime',len(files),'files',flush=True)


def bundle(target):
    if target.exists():
        raise FileExistsError(target)
    if not (RUNTIME.parent/'runtime-verified.json').is_file():
        prepare()
    checked = json.loads((RUNTIME.parent/'runtime-verified.json').read_bytes())
    if checked['embed_sha256']!=EXPECTED or checked['packages']!=PACKAGES:
        raise ValueError('Runtime manifest does not match')
    frozen = json.loads((BASE/'reports/release_snapshot.json').read_bytes())['sha256']
    for name,digest in frozen.items():
        if sha((BASE/name).read_bytes())!=digest:
            raise ValueError(f'Snapshot differs for {name}')
    for name in ('README.md','THIRD_PARTY.md','examples/SOURCES.md','reports/验证.md'):
        if not (BASE/name).exists():
            raise FileNotFoundError(name)
    entries = {}
    draft = target.with_name(target.name+'.'+secrets.token_hex(4)+'.part')
    target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(draft,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        def add(relative,data):
            if relative in entries or '..' in Path(relative).parts or Path(relative).is_absolute():
                raise ValueError(relative)
            z.writestr(ROOT+'/'+relative,data)
            entries[relative]=sha(data)
        for launcher in LAUNCHERS:
            raw = (BASE.parent/launcher).read_text(encoding='utf-8')
            raw = raw.replace('.venv\\Scripts\\python.exe','runtime\\python.exe').replace(' -X utf8',' -B -X utf8')
            raw = raw.replace('请先运行 guitar-studio 里的 setup.cmd 安装独立环境。','请先将整个吉他程序压缩包解压，再双击启动。')
            if '.venv' in raw or 'setup.cmd' in raw or 'runtime\\python.exe' not in raw:
                raise ValueError(launcher)
            add(launcher, raw.replace('\n','\r\n').encode('utf-8'))
        add('先读我.txt',('完整解压到可写文件夹，再双击「启动吉他.cmd」。\r\n'
                         '无需安装 Python、钢琴版或 MIDI 端口。按空格试听。用耳机接琴，先调低音量。\r\n'
                         '把音频拖到「拖入吉他录音.cmd」也可直接生成。保存位置为 guitar-studio\\takes。\r\n'
                         '详见 guitar-studio\\README.md。演奏和示例来源见 guitar-studio\\examples\\SOURCES.md。\r\n').encode('utf-8-sig'))
        for pattern in FILES:
            for p in sorted(BASE.glob(pattern)):
                key = p.relative_to(BASE).as_posix()
                if key not in SKIP and p.is_file() and not p.is_symlink():
                    add(APP+'/'+key,p.read_bytes())
        for key,digest in sorted(checked['files'].items()):
            p=RUNTIME/key
            if not p.resolve(strict=True).is_relative_to(RUNTIME.resolve()):
                raise ValueError(key)
            data=p.read_bytes()
            if sha(data)!=digest:
                raise ValueError(key)
            add(APP+'/runtime/'+key,data)
        add('SHA256.json',json.dumps(entries,ensure_ascii=False,indent=1).encode('utf-8'))
    with zipfile.ZipFile(draft) as archive:
        bad=archive.testzip()
        if bad is not None:
            raise ValueError(bad)
    draft.rename(target)
    print(target, len(entries),'files',target.stat().st_size, sha(target.read_bytes()),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--output',type=Path,default=DEFAULT)
    args=parser.parse_args()
    if args.prepare:
        prepare()
    else:
        bundle(args.output.resolve())
