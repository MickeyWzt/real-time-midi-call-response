"""Build reproducible local comparisons. Never overdub the original call."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import soundfile as sf

from studio.engine import respond, join, warmup
from studio.voice import active_level
from studio.library import BASE,CATALOG
from studio.features import mono
from .check_notes import double_audio
from .score import old_benchmark
from .corpus import OLD, RAW, REPORTS


def fingerprint(audio,sr):
    samples=mono(audio)
    k=int(.04*sr)
    w=np.lib.stride_tricks.sliding_window_view(samples,k)[::k//2]
    power=np.mean(w**2,1)
    keep=power>power.max()*.025
    f=np.fft.rfftfreq(k,1/sr)
    spectrum=(abs(np.fft.rfft(w[keep]*np.hanning(k),axis=1))**2).mean(0)
    bands=np.array([spectrum[(f>=a)&(f<a*2)].sum() for a in (62.5,125,250,500,1000,2000,4000,8000)])
    return np.sqrt(bands/max(1.e-10,bands.sum()))


def stats(x,y,sr):
    return {
        'level_db':round(float(20*np.log10(max(1.e-7,active_level(y,sr)))),3),
        'band_distance':round(float(np.linalg.norm(fingerprint(x,sr)-fingerprint(y,sr))/np.sqrt(2.)),5),
        'peak':round(float(np.max(abs(y))),5),
        'sha256_pcm':hashlib.sha256(np.asarray(y,dtype='<f4').tobytes()).hexdigest(),
    }


def take(name):
    if (OLD/(name+'.wav')).is_file():
        x,sr=sf.read(OLD/(name+'.wav'),dtype='float32')
        old,osr=sf.read(OLD/(name+'-dialogue.wav'),dtype='float32')
        assert sr==osr and np.allclose(x,old[:len(x)],atol=2.e-6)
        return x,sr,old[len(x)+round(.50*osr):]
    if (BASE/name/'legacy.wav').is_file():
        x,sr=sf.read(BASE/name/'input.wav',dtype='float32')
        old,osr=sf.read(BASE/name/'legacy.wav',dtype='float32')
        assert sr==osr
        return x,sr,old
    if name=='groove':
        # Real strumming sequence from the development split. The training/holdout
        # partition is by session, including both phone and pickup channels.
        path=RAW/'strums'/'recording_2027_line.wav'
        x,sr=sf.read(path,dtype='float32')
        x=x[int(.43*sr):int(7.69*sr)].copy()
        # A ringing chord from before the take was already audible at the
        # cut. Leave a quiet lead-in so injecting it does not create an attack.
        start=round(.082*sr)
        x[:start]=0
        x[start:start+round(.012*sr)]*=np.linspace(0,1,round(.012*sr))
        x[-int(.05*sr):]*=np.linspace(1,0,int(.05*sr))
        x*=.86/abs(x).max()
        return x,sr,None
    if name=='triple':
        from .check_polyphony import trio
        x,*_=trio(618573)
        return x,12000,None
    if name=='double':
        x,ref,bends,times=double_audio(789519)
        return x,12000,None
    if name=='rapid':
        x,sr,labels=old_benchmark(.125,'Middle',True)
        return x.astype('f'),sr,None
    if name=='fingerstyle':
        with zipfile.ZipFile(RAW/'audio_mono-mic.zip') as z:
            key='04_SS3-84-Bb_solo_mic.wav'
            x,sr=sf.read(io.BytesIO(z.read(key)),dtype='float32')
            x=x[:round(7.10*sr)]
            x[-round(.05*sr):]*=np.linspace(1,0,round(.05*sr))
            return x,sr,None
    if name=='drive':
        path=RAW/'drive.wav'
        if path.is_file():
            x,sr=sf.read(path,dtype='float32')
            return x,sr,None
    return None


def export(name, title):
    clip=take(name)
    if clip is None:
        return None
    x,sr,baseline=clip
    folder=BASE/name
    folder.mkdir(parents=True,exist_ok=True)
    def save(stem,samples):
        sf.write(folder/(stem+'.wav'),samples,sr,subtype='PCM_24')
    save('input',x)
    x,sr=sf.read(folder/'input.wav',dtype='float32')
    result=respond(x,sr,name=title)
    answer=result.reply
    save('reply',answer)
    save('dialogue',result.track('dialogue'))
    data=result.describe()
    (folder/'performance.json').write_text(json.dumps(data,indent=1,ensure_ascii=False),encoding='utf-8')
    checkpoint=dict(sr=sr,source=stats(x,x,sr),new=stats(x,answer,sr),answer_at=data['reply_at'],
                    call=[e.label for e in result.events],response=[e.label for e in result.plan.gestures])
    if baseline is not None:
        save('legacy',baseline)
        checkpoint['legacy']=stats(x,baseline,sr)
        # Loudness-match the isolated answers for the direct comparison.
        gain=min(active_level(answer,sr)/max(1.e-6,active_level(baseline,sr)),.96/(abs(baseline).max()+1.e-7))
        old=join(x,baseline*gain,sr)
        abc=join(old,answer,sr,.50)
        save('compare',abc)
        checkpoint['compare_old_at']=data['reply_at']
        checkpoint['compare_new_at']=round(len(old)/sr+.50,5)
        checkpoint['compare_old_gain']=float(gain)
    print(name,checkpoint['call'],'=>',checkpoint['response'],checkpoint['new']['band_distance'],flush=True)
    return checkpoint


def main():
    warmup()
    rows={}
    for name,title,_ in CATALOG:
        report=export(name,title)
        if report:
            rows[name]=report
    (REPORTS/'examples.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')


if __name__=='__main__':
    main()
