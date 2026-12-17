"""python -m studio take clip.wav   or   python -m studio web"""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import argparse
import json
import sys
from pathlib import Path

from .engine import TAKES, read_audio, respond
from .player import MODES
from .profile import TONE_NAMES
from .handoff import PACING
from .dialogue import Context


def main():
    cli=argparse.ArgumentParser(description="浮音吉他工作室 2 · 现场与录音对话")
    sub=cli.add_subparsers(dest='command',required=True)
    f=sub.add_parser('take',help="从文件接句")
    f.add_argument('inputs',type=Path,nargs='+')
    f.add_argument('--mode',choices=MODES,default='answer')
    f.add_argument('--seed',type=int,default=0)
    f.add_argument('--out',type=Path,default=TAKES)
    f.add_argument('--gate-db',type=float,default=-58.)
    f.add_argument('--tone',choices=TONE_NAMES,default='auto')
    f.add_argument('--pacing',choices=PACING,default='natural')
    f.add_argument('--together',action='store_true',help='将不同录音依次作为一场对话')
    f.add_argument('--support',action='store_true',help='较轻的伴奏声部')
    w=sub.add_parser('web',help="打开本机吉他工作室")
    w.add_argument('--port',type=int,default=0)
    w.add_argument('--no-browser',action='store_true')
    sub.add_parser('devices',help="检查声卡与采样率，不打开麦克风")
    args=cli.parse_args()
    if args.command=='web':
        from .web import serve
        serve(args.port,not args.no_browser)
    elif args.command=='devices':
        from .live import devices
        print(json.dumps(devices(),ensure_ascii=False,indent=2))
    else:
        failed=False
        memory=Context()
        for path in args.inputs:
            try:
                x,sr=read_audio(str(path))
                result=respond(x,sr,args.mode,args.seed,name=path.stem,gate_db=args.gate_db,
                               tone=args.tone,pacing=args.pacing,context=memory,support=args.support,completed=True)
                dest=result.save(args.out.resolve())
                if args.together:memory=result.commit(memory)
                if result.warning:
                    print(result.warning,file=sys.stderr)
                print(f'{path.name}   {len(result.events)} 次触弦 → {len(result.plan.gestures)} 次回应')
                print(dest/'dialogue.wav')
            except (ValueError,OSError,RuntimeError) as exc:
                print(f'{path.name}   {exc}',file=sys.stderr)
                failed=True
        if failed:
            return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
