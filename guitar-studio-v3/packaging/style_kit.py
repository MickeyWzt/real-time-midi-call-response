"""Build an offline Windows/macOS add-on from an explicit list of files."""
from pathlib import Path
import hashlib
import stat
import zipfile

ROOT=Path(__file__).resolve().parents[1]
NAME='Fuyin-Guitar-V3-Study'
ENTRY="""from pathlib import Path
import sys

kit=Path(__file__).resolve().parent
host=kit.parent
if sys.platform=='darwin':
    sys.path.insert(0,str(Path(sys.argv.pop(1)).resolve()/'vendor'))
sys.path[:0]=[str(kit),str(host)]
import fy
if Path(fy.__file__).resolve().parent!=(host/'fy').resolve():
    raise RuntimeError('Unable to locate the V3 runtime')
fy.__path__.insert(0,str(kit/'overrides'))
from duo_lab.reference_live import main
main()
"""
WIN=r"""@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
if not exist "..\runtime\python.exe" (
  echo 请将整个 Fuyin-Guitar-V3-Study 文件夹放在预览 2 的 fy 文件夹旁边。
  if "%~1"=="" pause
  exit /b 1
)
"..\runtime\python.exe" -I -B -X utf8 entry.py %*
if errorlevel 1 (
  if "%~1"=="" pause
  exit /b 1
)
"""
MAC="""#!/bin/bash
set -eu
cd "$(dirname "$0")"
runtime="../.runtime-$(uname -m)"
if [[ ! -f "$runtime/ready" ]]; then
    echo '请将整个 Fuyin-Guitar-V3-Study 放到预览 2 的 fy 旁，先运行一次预览 2 再退出。'
    exit 1
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec "$runtime/python/bin/python3" -I -B -X utf8 entry.py "$runtime" "$@"
"""

def build(folder):
    files={'entry.py':ENTRY.encode(),'启动示范学习版.cmd':WIN.replace('\n','\r\n').encode(),
           '启动示范学习版.command':MAC.encode()}
    for name in ('__init__.py','listener.py','partner.py','reference_fit.py',
                 'reference_player.py','reference_live.py','style.npz'):
        files['duo_lab/'+name]=(ROOT/'duo_lab'/name).read_bytes()
    for name in ('music.py','live.py'):
        files['overrides/'+name]=(ROOT/'fy'/name).read_bytes()
    for src,dst in [('LICENSE','LICENSE'),('duo_lab/README.md','README.txt')]:
        files[dst]=(ROOT/src).read_bytes()
    checks=''.join(hashlib.sha256(data).hexdigest()+'  '+name+'\n' for name,data in sorted(files.items()))
    files['SHA256SUMS.txt']=checks.encode()
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/(NAME+'.zip')
    with zipfile.ZipFile(target,'w') as z:
        for name,data in files.items():
            item=zipfile.ZipInfo(NAME+'/'+name)
            item.create_system=3
            item.external_attr=(stat.S_IFREG|(0o755 if name.endswith('.command') else 0o644))<<16
            z.writestr(item,data,compress_type=zipfile.ZIP_DEFLATED)
    print(target.name,hashlib.sha256(target.read_bytes()).hexdigest())

if __name__=='__main__':build(ROOT/'dist')
