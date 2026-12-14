"""Exercise the actual Windows batch files with a Unicode path and an offline input.

Run check_portable.py --workspace for source launchers or pass the package ZIP.
No web browser, input stream, physical audio output, or network calls are needed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import zipfile

from build_portable import BASE, DEFAULT, ROOT, APP, LAUNCHERS, sha


def execute(argv, cwd):
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(('PYTHON','CONDA','VIRTUAL_ENV'))}
    env['PATH']=str(Path(os.environ['SystemRoot'])/'System32')+';'+os.environ['SystemRoot']
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    result=subprocess.run([str(s) for s in argv],cwd=cwd,input=b'\r\n',capture_output=True,env=env,
                          timeout=180,creationflags=subprocess.CREATE_NO_WINDOW)
    log=(result.stdout+result.stderr).decode('utf-8',errors='replace')
    if result.returncode or 'Traceback (' in log:
        raise RuntimeError(log[-2300:])
    return log


def unpack(path):
    target=BASE/'data'/('独立检查 '+secrets.token_hex(3))
    target.mkdir(exist_ok=False)
    with zipfile.ZipFile(path) as archive:
        record=json.loads(archive.read(ROOT+'/SHA256.json'))
        names={ROOT+'/'+key for key in record.keys()}|{ROOT+'/SHA256.json'}
        if set(archive.namelist())!=names or len(names)!=len(archive.namelist()):
            raise ValueError('Zip index does not exactly match its manifest')
        for row in archive.infolist():
            dst=(target/row.filename).resolve()
            if not dst.is_relative_to((target/ROOT).resolve()) or dst.is_symlink():
                raise ValueError(row.filename)
            b=archive.read(row)
            if row.filename!=ROOT+'/SHA256.json' and sha(b)!=record[row.filename[len(ROOT)+1:]]:
                raise ValueError(row.filename)
            dst.parent.mkdir(exist_ok=True,parents=True)
            with dst.open('xb') as f:
                f.write(b)
    print('Extracted and verified',len(names),'files at',target,flush=True)
    return target/ROOT,len(names)


def check(root,portable):
    app=root/APP
    runtime=app/('runtime/python.exe' if portable else '.venv/Scripts/python.exe')
    runner=[runtime,'-B','-X','utf8']
    pathinfo=json.loads(execute(runner+['-c','import sys,json,studio,soundfile,sounddevice,numpy,scipy;print(json.dumps(dict(paths=sys.path,modules=[x.__file__ for x in (studio,soundfile,sounddevice,numpy,scipy)])))'],app))
    for key,values in pathinfo.items():
        if portable or key=='modules':
            for value in values:
                if not value or not Path(value).resolve().is_relative_to(app.resolve()):
                    raise AssertionError(value)
    print('All engine modules loaded locally',flush=True)
    prefix=[str(Path(os.environ['SystemRoot'])/'System32/cmd.exe'),'/d','/c']
    help_text=execute(prefix+[LAUNCHERS[0],'--help'],root)
    if '--no-browser' not in help_text or '--port' not in help_text:
        raise RuntimeError(help_text)
    with tempfile.TemporaryDirectory(dir=BASE/'data',prefix='录音 对照 ') as temp:
        tmp=Path(temp)
        source=tmp/'我的 木吉他.wav'
        source.write_bytes((app/'examples/acoustic/input.wav').read_bytes())
        box=tmp/'吉他 输出'
        log=execute(prefix+[LAUNCHERS[1],source,'--out',box],root)
        if 'dialogue.wav' not in log or len(list(box.glob('*/dialogue.wav')))!=1:
            raise AssertionError(log)
        dest=next(box.iterdir())
        features=json.loads((dest/'performance.json').read_bytes())
        assert features['instrument']=='current recording'
        assert len(features['call'])==6 and len(features['answer'])==8
        stamps={}
        for k in ('input','reply','dialogue'):
            actual=(dest/(k+'.wav')).read_bytes()
            wanted=(app/'examples/acoustic'/(k+'.wav')).read_bytes()
            if actual!=wanted:
                raise AssertionError(k+' not bit identical')
            stamps[k]=sha(actual)
    names=json.loads(execute(runner+['-m','studio','devices'],app))
    log=execute(runner+['-m','unittest','discover','-s','tests','-p','test_*.py','-v'],app)
    count=int(re.search(r'Ran (\d+) tests',log).group(1))
    if count<25 or not log.rstrip().endswith('OK'):
        raise AssertionError(log[-800:])
    return dict(portable=portable,isolated_imports=portable,web_launcher_help=True,
                input_and_output_sha256=stamps,web_api_covered=True,tests=count,
                device_endpoints_inspected=len(names),microphone_opened=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',action='store_true')
    parser.add_argument('--zip',type=Path,default=DEFAULT)
    args=parser.parse_args()
    (BASE/'data').mkdir(exist_ok=True)
    if args.workspace:
        report=check(BASE.parent,False)
    else:
        root,n=unpack(args.zip)
        report=check(root,True)
        report.update(files=n,archive_sha256=sha(args.zip.read_bytes()),archive_bytes=args.zip.stat().st_size)
    print(json.dumps(report,indent=2),flush=True)
    path=BASE/'reports'/('workspace.json' if args.workspace else 'portable.json')
    path.write_text(json.dumps(report,indent=2),encoding='utf-8')
