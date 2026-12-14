"""Silent driver-paced verification. Never open a microphone or play test sound.

PortAudio requests real output buffers. The production callback receives a
file as input; its response goes to a scratch buffer. Only zeros go to the
device. This cannot measure D/A, physical loop latency or acoustic feedback.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
import soundfile as sf

from studio.engine import ROOT, warmup
from studio.features import change_rate
from studio.library import sample
from studio.live import Live, PhraseGate, devices


def replay(name,sr,device,channels,manual=False):
    import sounddevice as sd
    audio,rate,*_=sample(name)
    y=change_rate(audio,rate,sr)
    y=np.pad(y,(round(.18*sr),0))
    pos=0
    result=[]
    rendered=[]
    stamps={}
    warnings=[]
    work=[]
    ready=threading.Event()
    done=threading.Event()
    live=Live()
    live.rate=sr
    # Leave enough time for the button to be pressed after a trailing rest.
    # An automatic closure must not be counted as a successful manual test.
    pause_ms=800 if manual else 260
    live.detector=PhraseGate(sr,gate_db=-48.,pause_ms=pause_ms)
    live.status='listening'
    # Check the second physical channel, including a hostile unused channel.
    live.channel=1
    live.on_result=result.append
    live.thread=threading.Thread(target=live._worker,daemon=True)
    live.thread.start()

    def callback(outdata,frames,times,status):
        nonlocal pos
        outdata.fill(0)
        if not ready.is_set() or done.is_set():
            return
        tick=time.perf_counter()
        n=max(0,min(frames,len(y)-pos))
        x=np.zeros((frames,2),'f')
        x[:,0]=.005
        if n:
            x[:n,1]=y[pos:pos+n]
        if pos+frames>=len(y) and 'end' not in stamps:
            stamps['end']=tick+n/sr
            if manual:
                live.manual.set()
        if status:
            warnings.append(str(status))
        block=np.empty((frames,channels),'f')
        live._callback(x,block,frames,times,status)
        if 'begin' not in stamps:
            stamps['begin']=tick
        if live.detector.analyzer.logged and 'first' not in stamps:
            stamps['first']=tick
        if live.status=='thinking' and 'decide' not in stamps:
            stamps['decide']=tick
        if live.cursor>0:
            if 'reply' not in stamps:
                stamps['reply']=tick
            rendered.append(block[:,0].copy())
        if live.status=='error' or (live.status=='settling' and live.cursor>0):
            done.set()
        work.append((time.perf_counter()-tick)*1000)
        pos+=frames

    try:
        with sd.OutputStream(device=device,channels=channels,samplerate=sr,blocksize=0,dtype='float32',
                             latency='low',callback=callback) as stream:
            claimed=stream.latency
            ready.set()
            if not done.wait(timeout=len(y)/sr+14):
                raise RuntimeError((name,live.snapshot()))
        if live.status=='error' or not len(result):
            raise RuntimeError(live.snapshot())
        r=result[0]
        if manual and r.stop_reason!='manual':
            raise AssertionError((name,'manual request was preempted',r.stop_reason))
        actual=np.concatenate(rendered)[:len(r.reply)]
        error=float(abs(actual-r.reply*live.gain).max())
        if error>1.e-6:
            raise AssertionError(error)
        end=stamps.get('end',stamps['begin']+len(y)/sr)
        if live.last_close is None:
            raise AssertionError("Turn closure was not recorded")
        after=1000*(stamps['reply']-live.last_close)
        contact=np.argmax(np.abs(y)>.076*abs(y).max())/sr
        details=dict(example=name,call=[g.label for g in r.events],answer=[g.label for g in r.plan.gestures],
                     sample_rate=sr,method='manual' if manual else 'auto',blocks=len(work),pause_ms=pause_ms,
                     host_output_ms=round(1000*claimed,3),
                     first_ms=round((stamps['first']-stamps['begin']-contact)*1000,2) if 'first' in stamps else None,
                     after_gate_to_buffer_ms=round(after,2),
                     estimated_quiet_to_buffer_ms=round(after+r.milliseconds['quiet_before_response'],2)
                         if r.stop_reason=='pause' else None,
                     stop_reason=r.stop_reason,prepared_during_rest=r.prepared_during_rest,reuse=r.analysis_reuse,
                     file_end_offset_ms=round((stamps['reply']-end)*1000,2),
                     ms={k:round(v,3) for k,v in r.milliseconds.items()},
                     callback_p99_ms=round(float(np.percentile(work,99)),3),
                     max_difference=error,buffer_flags=warnings,dropped=live.dropped)
        print(name,details,flush=True)
        return details
    finally:
        live.stop()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--examples',nargs='+',default=['acoustic','eight-strokes','bend','string-skips','rapid','groove','drive','double'])
    parser.add_argument('--manual',action='store_true')
    args=parser.parse_args()
    warmup()
    choices=[item for item in devices() if item['kind']=='output' and item['host']=='Windows WASAPI'
             and 'Realtek' in item['name']]
    if not choices:
        raise SystemExit("No Realtek WASAPI endpoint. No other device was opened.")
    dest=choices[0]
    print('silent output clock only',dest,flush=True)
    report={'note':'File injection via a silent output clock. No microphone, actual audible output, or physical latency measurement.',
            'device':dest,'cases':[]}
    for name in args.examples:
        report['cases'].append(replay(name,dest['rates'][0],dest['index'],dest['channels'],args.manual))
    target='stream_manual.json' if args.manual else 'stream.json'
    (ROOT/'reports'/target).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')


if __name__=='__main__':
    main()
