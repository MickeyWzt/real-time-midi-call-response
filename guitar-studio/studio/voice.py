"""Stereo, phrase-local guitar voice. No fixed instrument or fallback soundfont.

Whole strokes retain the simultaneous pick noise and body response. For a new
fingering, keep the shared strings and change only the moving voice(s). New
single notes borrow from the nearest physical pluck, optionally flattening its
pitch path. A string's release is damped when that same string is touched again.
"""
from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np
from scipy import fft, ndimage, signal

from .events import Touch
from .listen import rms
from .pitch import frequency


def stereo(x):
    a=np.asarray(x,dtype='f')
    return a[:,None] if a.ndim==1 else a


def fade(audio, count, incoming=False):
    n = min(len(audio),max(2,int(count)))
    w = (np.sin(np.linspace(0,np.pi/2,n,dtype='f'))**2)[:,None]
    if incoming:
        audio[:n] *= w
    else:
        audio[-n:] *= w[::-1]
    return audio


def active_level(audio, sr):
    """RMS of active 40 ms blocks. Include both channels in power measurement."""
    x = stereo(audio)
    k = min(len(x),int(sr*.04))
    if k==0:
        return 0.
    windows = np.lib.stride_tricks.sliding_window_view(x,k,axis=0)[::max(1,k//2)]
    e = np.mean(windows**2,axis=(1,2))
    use = e[e>e.max()*.025]
    return math.sqrt(float(use.mean())) if len(use) else 0.


def _body_profile(audio,sr):
    """Smoothed active spectrum. A note's harmonics must not become EQ notches."""
    x=stereo(audio)
    k=min(len(x),round(sr*.067))
    windows=np.lib.stride_tricks.sliding_window_view(x,k,axis=0)[::max(1,k//2)]
    # Bound cost for a long phrase without changing the frequency grid.
    windows=windows[::max(1,len(windows)//96)]
    energy=np.mean(windows*windows,axis=(1,2))
    idx=energy>max(1.e-10,float(energy.max())*.035)
    grid=55.*2.**(np.arange(0.,8.55,.10))
    if not idx.any():
        return grid,np.zeros_like(grid)
    freq=fft.rfftfreq(k,1./sr)
    raw=np.abs(fft.rfft(windows[idx]*np.hanning(k).astype('f'),axis=-1))**2
    power=raw.mean((0,1)).astype(float)
    # Integrate over a wide log-frequency neighborhood, far wider than a fret.
    loghz=np.log2(np.maximum(freq,30.)/55.)
    hist=np.bincount(np.clip(np.rint(loghz*10).astype(int),0,len(grid)-1),weights=power,minlength=len(grid))
    smooth=ndimage.gaussian_filter1d(hist,4.1,mode='nearest')
    return grid,smooth/max(1.e-12,smooth.sum())


def body_match(call,answer,sr):
    """Small, broad corrections to retain the source's spectral balance."""
    if min(len(call),len(answer))<sr*.11:
        return answer
    grid,ref=_body_profile(call,sr)
    _,generated=_body_profile(answer,sr)
    safe=max(1.e-9,float(ref.max())*.002)
    correction=10.*np.log10((ref+safe)/(generated+safe))
    ratio=(ref+generated)/(np.max(ref+generated)+1.e-9)
    db=np.clip(correction*.67,-2.7,2.7)*np.minimum(1.,ratio/.018)
    db=ndimage.gaussian_filter1d(db,1.8)
    keep=grid<sr*.48
    freq=np.r_[0.,grid[keep],sr*.50]
    gain=10.**(np.r_[0.,db[keep],0.]/20.)
    k=round(sr*.0075)*2+1
    taps=signal.firwin2(k,freq,gain,fs=sr).astype('f')
    out=signal.oaconvolve(answer,taps[:,None],mode='same',axes=0)
    return fade(out,sr*.0012,True)


def transpose(samples, semitones, rate, cancel=()):
    """Resample at constant or contour-compensated speed, preserving stereo."""
    if not cancel and abs(semitones)<1e-6:
        return samples.copy()
    ratio=2.**(semitones/12)
    source = samples
    if ratio>1.16:
        source = signal.sosfilt(signal.butter(5,.94/ratio,output='sos'),source,axis=0).astype('f')
    timeline=np.arange(len(source))
    if cancel:
        tt,delta=np.asarray(cancel).T
        offsets = np.interp(timeline/rate,tt,ndimage.median_filter(delta,3,mode='nearest'))
        # A positive input bend needs slower playback to land on a fixed pitch.
        ts = np.cumsum(np.exp2(np.clip(offsets,-12.,12.)/12.)/ratio)
        ts -= ts[0]
        target = np.arange(int(ts[-1])+1)
    else:
        ts = timeline
        target = np.arange(0,len(source)-1,ratio)
    return np.stack([np.interp(target,ts,a) for a in source.T],axis=1).astype('f')



def clean_note(samples,sr,source,level,reference):
    """Attenuate room sound after a quiet pluck, trim the next pick from its tail."""
    if len(samples)<.115*sr or source.multi:
        return samples
    # Avoid replaying the first attack of the following note in an extended tail.
    n=max(16,round(.008*sr))
    envelope=np.sqrt(np.mean(samples[:len(samples)//n*n].reshape(-1,n,samples.shape[1])**2,axis=(1,2)))
    transient=np.sqrt(np.mean(np.diff(samples[:len(envelope)*n],axis=0,prepend=samples[:1]).reshape(-1,n,samples.shape[1])**2,axis=(1,2)))
    start=max(10,len(envelope)-15)
    cut=len(samples)
    for i in range(start,len(envelope)):
        old=np.median(envelope[i-6:i])
        bright=np.median(transient[i-6:i])
        if ((envelope[i]>old*1.7 and transient[i]>bright*1.8) or
                (transient[i]>bright*4. and transient[i]>.22*transient.max())):
            cut=(i-1)*n
            break
    if cut>round(.14*sr):
        # If the event already released, stop at the end of stable vibration.
        end=min(cut//n,len(envelope))
        q=float(np.median(envelope[max(4,end-12):max(5,end-5)]))
        if q>1.e-6 and np.mean(envelope[end-3:end])<q*.42:
            falling=np.flatnonzero(envelope[max(1,end-8):end]<q*.63)
            if len(falling):
                cut=max(int(.09*sr),(max(1,end-8)+int(falling[0]))*n)
    x=samples[:cut]
    if level>.82*reference or not source.pitch_paths or len(x)<.16*sr:
        return x
    # Only the quiet, sustained part needs this. Preserve the natural noisy attack.
    k=int(sr*.058)//4*4
    hop=k//4
    win=np.hanning(k).astype('f')
    padded=np.pad(x,((k//2,k),(0,0)))
    frames=np.lib.stride_tricks.sliding_window_view(padded,k,axis=0)[::hop]
    z=fft.rfft(frames*win,axis=-1)
    times=np.arange(len(z))*hop/sr
    tt,v=np.asarray(source.pitch_paths[0][1]).T
    offset=np.interp(times,tt,ndimage.median_filter(v,3,mode='nearest'))
    freq=fft.rfftfreq(k,1./sr)[None,:]
    base=frequency(source.notes[0]+offset[:,None])
    order=np.clip(np.rint(freq/base),1.,36.)
    width=np.maximum(23.,freq*.022)
    harmonic=np.exp(-.5*((freq-order*base)/width)**2)
    power=np.mean(abs(z)**2,axis=1)
    share=(power*harmonic).sum(1)/np.maximum(1.e-9,power.sum(1))
    degree=np.clip((times-.048)/.11,0.,1.)*np.clip((.985-share)*3.8,.19,.97)
    keep=(1.-degree[:,None]*(1.-harmonic)).astype('f')
    block=fft.irfft(z*keep[:,None,:],n=k,axis=-1)*win
    y=np.zeros_like(padded)
    for j,b in enumerate(block):
        y[j*hop:j*hop+k]+=b.T
    restored=y[k//2:k//2+len(x)]*(2./3.)
    # Noisier tail is not evidence of an additional sustained note.
    good=np.flatnonzero((ndimage.minimum_filter1d(share,3)<.52)&(times>.20))
    exit_at=len(x)
    if len(good):
        exit_at=min(len(x),int((times[good[0]]-.036)*sr))
    restored[:hop]=x[:hop]
    return restored[:exit_at]


def ring(samples,wanted,sr,nominal):
    """Continue only demonstrably periodic sound, retaining phase across channels.

    Choose a clean interior tail before finger-lift noise, recover the period
    from the recording near the requested landing pitch and overlap copies of
    that tail. No oscillator, replacement pickup, or external sound source.
    """
    if wanted-len(samples)<.075*sr or len(samples)<.105*sr:
        return None
    nominal=frequency(nominal)
    k=int(min(.038*sr,len(samples)*.22))
    ch=int(np.argmax((samples*samples).mean(0)))
    x=samples[:,ch]
    reference=rms(x[:int(.085*sr)])
    period=sr/nominal
    best=(0.,0,0)
    for end in range(len(x),max(round(.092*sr),len(x)-round(.090*sr)),-int(sr*.009)):
        anchor=x[end-k:end]
        volume=rms(anchor)
        if volume<.12*reference:
            continue
        back=min(end-k-int(.033*sr),round(.108*sr))
        if back<k:
            continue
        src=x[end-k-back:end]
        cc=signal.correlate(src,anchor,mode='valid',method='fft')
        energy=np.cumsum(np.r_[0.,src*src],dtype=np.float64)
        norm=np.sqrt(np.maximum(1.e-13,(energy[k:]-energy[:-k])*float(anchor@anchor)))
        lag=back-np.arange(len(cc))
        # A whole number of periods is preferred, but use the measured waveform
        # rather than transposing an out-of-tune or moving string to perfect pitch.
        drift=np.abs(lag/period-np.round(lag/period))
        score=cc/norm-.06*drift-.035*(1.-lag/back)
        score[lag<max(k, .025*sr)]=-2.
        idx=int(score.argmax())
        value=float(score[idx])-.07*(len(x)-end)/(.09*sr)
        if value>best[0]:
            best=(value,end,int(lag[idx]))
        if value>.88:
            break
    quality,end,cycle=best
    if quality<.65:
        return None
    grain=samples[end-k-cycle:end].copy()
    # The overlap already includes the natural decay. Correct it before applying
    # a single smooth release, avoiding an audible amplitude pulse at every cycle.
    head=rms(grain[:k])
    tail=rms(grain[-k:])
    ratio=np.clip(tail/max(head,1.e-7),.43,1.15)
    grain*=np.exp(np.log(ratio)*(1.-np.arange(len(grain))/cycle))[:,None]
    cross=(np.sin(np.linspace(0,np.pi/2,k))**2).astype('f')[:,None]
    y=np.zeros((wanted+cycle,samples.shape[1]),'f')
    y[:end]=samples[:end]
    for pos in range(end-k,wanted-k,cycle):
        y[pos:pos+k]*=1.-cross
        y[pos:pos+k]+=grain[:k]*cross
        y[pos+k:pos+k+cycle]=grain[k:]
    tau=np.clip(.49-.125*np.log2(nominal/316.),.31,.69)
    time=np.arange(wanted-end)/sr
    y[end:wanted]*=np.exp(-time/tau)[:,None]
    return y[:wanted]


def _extend(samples, wanted, sr):
    """Continue a resonant tail with phase-matched overlap and decaying energy."""
    if len(samples)>=wanted:
        return samples[:wanted].copy()
    if len(samples)<round(sr*.071):
        return np.pad(samples,((0,wanted-len(samples)),(0,0)))
    x=samples
    # Leave a naturally completed release alone. Looping its noise floor hisses.
    early=rms(x[:int(.08*sr)])
    if rms(x[-int(.028*sr):])<early*.085:
        return np.pad(x,((0,wanted-len(x)),(0,0)))
    if len(x)>.115*sr:
        # Remove the original short gate release before extending the ring.
        tail = int(.034*sr)
        if rms(x[-tail//2:])<.62*rms(x[-2*tail:-tail]):
            x = x[:-tail]
    k = min(round(sr*.036), len(x)//4)
    search = min(len(x)-k, int(.158*sr))
    start = len(x)-k-search
    mono=x[:,int(np.argmax((x*x).mean(0)))]
    tail = mono[-k:]
    ref = mono[start:-k]
    if len(ref)<k*2:
        return np.pad(x,((0,wanted-len(x)),(0,0)))
    corr=signal.correlate(ref,tail,mode='valid',method='fft')
    norm=np.cumsum(np.r_[0.,ref*ref],dtype=np.float64)
    corr = corr / np.sqrt(np.maximum(1.e-12,norm[k:]-norm[:-k]))
    best=start+int(np.argmax(corr))
    # A poor phase match is often a finger lift or a new attack. Don't turn
    # that transient into a pulse train. Use a stable interior or let it decay.
    coherence=float(corr.max()/max(1e-8,np.linalg.norm(tail)))
    if coherence<.37:
        return np.pad(fade(x.copy(),k),((0,wanted-len(x)),(0,0)))
    chunk = x[best:]
    cycle = len(chunk)-k
    out = np.zeros((wanted+cycle,x.shape[1]),'f')
    out[:len(x)] = x
    pos=len(x)-k
    cross = (np.sin(np.linspace(0,np.pi/2,k,dtype='f'))**2)[:,None]
    adjust=np.clip(rms(x[-k:])/max(rms(chunk[:k]),1.e-6),.78,1.025)
    value=1.
    while pos+k<wanted:
        value*=adjust
        out[pos:pos+k] *= 1.-cross
        out[pos:pos+k] += chunk[:k]*value*cross
        out[pos+k:pos+k+cycle] = chunk[k:]*value
        pos+=cycle
    out[len(x):wanted] *= np.exp(-np.arange(wanted-len(x))/(sr*.49))[:,None]
    return out[:wanted]


def layers(samples, sr, notes):
    """Soft harmonic masks sum to unity. Preserve channel phase and pick residue."""
    if len(notes)==1:
        return [samples.copy()]
    k = min(int(sr*.082)//4*4,len(samples)//4*4)
    if k<128:
        return [samples*(1/len(notes)) for _ in notes]
    hop=k//4
    win=np.hanning(k).astype('f')
    padded=np.pad(samples,((k//2,k),(0,0)))
    frames=np.lib.stride_tricks.sliding_window_view(padded,k,axis=0)[::hop]
    z=fft.rfft(frames*win,axis=-1)
    frequencies=fft.rfftfreq(k,1/sr)
    fundamental=frequency(np.asarray(notes))[:,None]
    harmonic=np.maximum(1,np.rint(frequencies/fundamental))
    # Allow slight stiffness and tuning spread in upper partials.
    center = fundamental*harmonic*(1.+.000014*harmonic**2)
    error = abs(frequencies-center)/np.maximum(10.,.012*frequencies)
    match = np.exp(-.5*error**2)/(harmonic**.87)
    power = np.sqrt((np.abs(z)**2).mean((0,1)))
    support = ((match*(harmonic<=4.)) @ power) / np.maximum(1.,(match*(harmonic<=4.)).sum(1))
    support = (.32+support/max(1.e-6,float(support.mean())))**.40
    match *= support[:,None]
    match += .009
    masks=(match / np.maximum(1.e-9,match.sum(0))).astype('f')
    waves=[]
    for mask in masks:
        block=fft.irfft(z*mask,n=k,axis=-1)*win
        y=np.zeros_like(padded)
        for r,b in enumerate(block):
            y[r*hop:r*hop+k]+=b.T
        waves.append(y[k//2:k//2+len(samples)]*(2./3.))
    # Account for short beginning/ending windows and roundoff.
    residual=(samples-np.sum(waves,axis=0))/len(notes)
    return [w+residual for w in waves]


@dataclass
class Take:
    samples: np.ndarray
    event: Touch
    level: float
    start: int
    parts: list | None = None
    cleaned: np.ndarray | None = None


class Voice:
    """Bank lifetime is exactly one call, including any optional calibration."""
    def __init__(self,audio,rate,events):
        self.mono = audio.ndim==1
        self.audio=stereo(audio)
        self.sr=rate
        self.events=events
        self.takes=[]
        self.log=[]
        self.prior_plucks=[]
        for i,g in enumerate(events):
            start = max(0,round(((g.t if g.capture is None else g.capture)-.002)*rate))
            if i+1<len(events):
                nxt=events[i+1]
                stop = int(((nxt.t if nxt.capture is None else nxt.capture)-.002)*rate)
            else:
                stop = len(audio)
            stop = max(start+8,min(stop,start+int((g.duration+.05)*rate),start+rate*4))
            clip = self.audio[start:stop]
            self.takes.append(Take(clip,g,rms(clip[:round(.105*rate)]),start))
        self.reference = float(np.median([c.level for c in self.takes]))

    def split(self,index):
        voice = self.takes[index]
        if voice.parts is None:
            voice.parts=layers(voice.samples,self.sr,voice.event.notes)
        return voice.parts

    def single(self,g):
        note = g.notes[0]
        expressive = g.articulation in ('bend-like','slide-like','vibrato-like')
        anchor = g.articulation in ('bend-like','slide-like')
        def metric(option):
            i,j,src = option
            event=self.events[i]
            reuse = self.prior_plucks[-5:].count(i)
            return (abs(src-note)+.46*(event.strings[j][0]!=g.strings[0][0])+.58*reuse+
                    3.6*event.multi+.26*(i!=g.source)+.72*(event.duration<.13)+
                    1.12*(not expressive and event.articulation!='pick')+
                    7.*(anchor and g.source!=i)+
                    1.8*max(0.,.69-self.takes[i].level/max(1.e-6,self.reference))+
                    1.25*max(0.,min(.95,g.duration)-event.duration))
        candidates=[(i,j,p) for i,e in enumerate(self.events) for j,p in enumerate(e.notes)]
        i,j,old=min(candidates,key=metric)
        self.prior_plucks.append(i)
        src=self.takes[i]
        paths=dict(src.event.pitch_paths)
        flatten=paths.get(src.event.strings[j][0],()) if not expressive and src.event.articulation!='pick' else ()
        if src.event.multi:
            original=self.split(i)[j]
        else:
            if src.cleaned is None:
                src.cleaned=clean_note(src.samples,self.sr,src.event,src.level,self.reference)
            original=src.cleaned
        self.log.append(dict(source=i, route='pitch-path' if expressive else 'pluck',
                             semitones=int(note-old),flattened=bool(flatten)))
        return transpose(original,note-old,self.sr,flatten)

    def stroke(self,g):
        src=self.takes[g.source]
        original=src.event
        diffs = [n-p for n,p in zip(g.notes,original.notes)]
        same = len(diffs)==len(g.notes)==len(original.notes)
        if (same and len(set(diffs))==1 and original.articulation in ('moving-pair','moving-chord') and
                g.articulation not in ('moving-pair','moving-chord')):
            # Resolve without replaying the pitch movement on every repetition.
            # Keep the stable attack up to the first excursion.
            point=min((t for _,curve in original.pitch_paths for t,d in curve if t>.072 and abs(d)>.50),
                      default=.20)
            part=src.samples[:round(self.sr*min(.25,max(.105,point)))]
            route='double-release' if len(diffs)==2 else 'chord-release'
            self.log.append(dict(source=g.source,route=route,semitones=diffs[0]))
            return transpose(part,diffs[0],self.sr)
        if same and len(set(diffs))==1 and (g.up is None or original.up==g.up):
            self.log.append(dict(source=g.source,route='intact',semitones=diffs[0]))
            return transpose(src.samples,diffs[0],self.sr)
        if same and original.up==g.up:
            # Keep the attack, sustain, effects and every unmoved string intact.
            self.log.append(dict(source=g.source,route='ornament',semitones=diffs))
            y=src.samples.copy()
            for i,d in enumerate(diffs):
                if d:
                    part=self.split(g.source)[i]
                    y -= part
                    y += _extend(transpose(part,d,self.sr),len(y),self.sr)
            return y
        # No matching stroke direction was captured. Rearticulate by physical
        # string order, never by sorting pitches or reversing a waveform.
        wanted = len(src.samples)+round(g.spread*self.sr)
        y=np.zeros((wanted,self.audio.shape[1]),'f')
        notes=list(enumerate(g.strings))
        if g.up:
            notes.reverse()
        for k,(i,(s,p)) in enumerate(notes):
            j=min(range(len(original.notes)),key=lambda j:abs(original.notes[j]-p)+.75*(s!=original.strings[j][0]))
            a=self.split(g.source)[j]
            # Align the extracted layer to its original contact before placing
            # it in the opposite direction. Reversing samples reverses decay.
            original_index = len(original.notes)-1-j if original.up else j
            delay=original.spread*original_index/max(1,len(original.notes)-1)
            skip=min(len(a)//3,round(delay*self.sr))
            z=transpose(a[skip:],p-original.notes[j],self.sr)
            if len(z)>2:
                fade(z,.0008*self.sr,True)
            offset=round(k*g.spread*self.sr/max(1,len(notes)-1))
            size=min(len(z),wanted-offset)
            y[offset:offset+size] += z[:size]
        self.log.append(dict(source=g.source,route='brush',semitones=diffs))
        return y

    def render(self,plan):
        sr=self.sr
        last=plan.gestures[-1]
        duration=max(t.t+t.duration for t in plan.gestures)+.14
        y=np.zeros((math.ceil(duration*sr),self.audio.shape[1]),'f')
        for i,g in enumerate(plan.gestures):
            if g.linked:
                continue
            end=i+1
            while end<len(plan.gestures) and plan.gestures[end].linked:
                end+=1
            group=plan.gestures[i:end]
            tail=group[-1]
            if len(group)>1:
                first_part=self.takes[g.source]
                final_part=self.takes[tail.source]
                a=self.audio[first_part.start:final_part.start+len(final_part.samples)]
                for h in group:
                    self.log.append(dict(source=h.source,route='continuous',semitones=0,group_start=i))
            else:
                a = self.stroke(g) if g.multi else self.single(g)
            damped = g.articulation=='damped'
            affected={s for h in group for s,n in h.strings}
            next_at=next((t.t for t in plan.gestures[end:] if affected.intersection(s for s,n in t.strings)),duration)
            natural=.016 if damped else .065 if g.multi else .100
            target=min(tail.t-g.t+tail.duration+natural,next_at-g.t+(.023 if g.multi else .011))
            begin=round(g.t*sr)
            n=min(len(y)-begin,max(int(.038*sr),round(sr*target)))
            ringout=None
            if not g.multi and g.articulation in ('pick','slide-like') and n>.34*sr:
                note=g.notes[0]
                if g.articulation=='slide-like' and g.pitch_paths:
                    trace=g.pitch_paths[0][1]
                    note+=float(np.median([v for t,v in trace[-7:]]))
                ringout=ring(a,n,sr,note)
            a = _extend(a,n,sr) if ringout is None else ringout
            if ringout is not None:
                self.log[-1]['ring_from_recording']=True
            # Normalize only the attack, so the source's decay survives.
            attack = rms(a[:min(round(.105*sr),len(a))])
            level = self.reference*g.gain/max(attack,1.e-6)
            if damped:
                a *= np.exp(-np.arange(n)/max(1,1.12*n))[:,None]
            fade(a,sr*.0025,True)
            fade(a,sr*min(.150 if g is last else .024 if g.multi and not damped else .052,.33*n/sr))
            y[begin:begin+n] += a*min(4.,level)
        db = active_level(self.audio,sr)
        target = min(.25,db*.96)
        y = body_match(self.audio,y,sr)
        actual=active_level(y,sr)
        if actual<1.e-8:
            raise ValueError("没有可回放的吉他音频。")
        mul=min(target/actual,.948/max(float(np.max(np.abs(y))),1.e-7))
        y*=mul
        fade(y,.005*sr)
        return y[:,0] if self.mono else y
