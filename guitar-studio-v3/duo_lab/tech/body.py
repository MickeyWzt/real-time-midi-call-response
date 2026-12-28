"""String-specific damping, resonant aftersound and quiet finger lifts.

An optional refinement of the 06 performer. All gains are relative to the
played note. This module has no access to the other player's future audio.
"""
from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
import math
import numpy as np
from scipy import signal
from fy.instrument import OPEN, SR, voice
from fy.paths import ASSETS
from .nylon import Nylon, power
from .touch import Finger, PlayingStrings, LINK, NOISE, fade_in, ramp
from .decay import decay

ANCHORS = (.097,.166,.2865,.436,.675,.918)
BINS = ((.077,.117),(.142,.190),(.255,.318),(.397,.475),(.624,.726),(.859,.977))
STANDARD = ('pick','roll','up','down','fan','tremolo')


def energy_curve(y):
    scale=power(y[1104:3504])
    return np.asarray([20.*math.log10(power(y[round(a*SR):round(b*SR)])/scale)
                       for a,b in BINS],float)


class Board(Nylon):
    def __init__(self):
        super().__init__()
        # A few notes have a very short fundamental and then mostly body
        # noise. A nearby finger take on that wire can sustain them better.
        self.fallback={}
        curves={key:energy_curve(value[0]) for key,value in self.map.items()}
        clean=self.map.copy()
        for (s,p),env in curves.items():
            if env[1]>-7.6 or env[2]>-12.:continue
            choices=[]
            for d in (-1,1,-2,2):
                key=(s,p+d)
                if key not in self.colours or curves[key][2]<-9.:continue
                shade=abs(self.colours[key][0]-self.colours.get((s,p),self.colours[key])[0])
                choices.append((abs(d)+.22*shade,key))
            if choices:
                src=min(choices)[1]
                self.map[s,p]=clean[src]
                self.fallback[s,p]=src
                if (s,p) in self.colours:self.colours[s,p]=self.colours[src]
        self.curves={}
        self.tips={}
        # Reuse the original fingertip transient. Preserve the difference
        # between nylon and a steel-string microphone rather than copying
        # its treble level. Only a fraction of the missing edge is restored.
        sos=signal.butter(2,2120.,btype='highpass',fs=SR,output='sos')
        t=np.arange(round(SR*.184))/SR
        fade=np.exp(-t/.130)*np.minimum(1.,(.184-t)/.074)**2
        for (s,p) in self.map:
            if p-OPEN[s]>13:continue
            for shift in (0,-1,1,-2,2):
                if (s,p+shift) not in self.map:continue
                m=Finger(0.,s,p,.46,1.03,take=shift)
                y=voice(self,m,0)
                self.curves[s,p,shift]=energy_curve(y)
                edge=signal.sosfiltfilt(sos,y[:len(t)+192])[:len(t)]
                brightness=20.*math.log10(power(edge[:1680])/power(y[1104:3504]))
                desired=-23.5+.31*(p-55.)
                db=float(np.clip(.52*(desired-brightness),-.55,5.8))
                self.tips[s,p,shift]=(edge*fade/.46*(10**(.05*db)-1.)).astype('f')
        with np.load(ASSETS/'lift06.npz',allow_pickle=False) as z:
            self.lifts=z['pcm'].astype('f')/2200.
            self.lifts.flags.writeable=False

    def alternate(self,n,last,tint):
        shift=super().alternate(n,last,tint)
        k=n.string,n.pitch+shift
        old=n.string,last
        if self.fallback.get(k,k)==self.fallback.get(old,old):
            for d in (0,-1,1,-2,2):
                other=n.string,n.pitch+d
                if (other in self.colours and self.fallback.get(other,other)!=self.fallback.get(old,old)
                        and abs(self.colours[k][0]-self.colours[other][0])<4.7):
                    return d
        return shift


@lru_cache(maxsize=1)
def board():
    return Board()


def shape(y,m,pred,curve):
    # Retain the take's own early attack and natural fluctuations within
    # each measurement window. Only move its slow envelope partway.
    held=m.hold
    points=[.051]
    levels=[1.]
    previous=last_target=0.
    for t,limit,target,raw in zip(ANCHORS,BINS,pred[:6],curve):
        if limit[1]>held+.013:break
        target=min(last_target-.22,target)
        last_target=target
        amount=max(-3.6,min(4.15,(target-raw)*.50))
        amount=max(previous-3.,min(previous+3.,amount))
        points.append(t)
        levels.append(10**(.05*amount))
        previous=amount
    if len(points)>1:
        y*=np.interp(ramp(len(y)),np.multiply(points,SR),levels)


def ring(y,m,pred,rr,bank,with_noise):
    """A quick fingertip stop leaves a softer, differently timed decay."""
    edge=round(SR*m.hold)
    open_string=m.pitch==OPEN[m.string]
    slow=open_string or m.kind in LINK+('vibrato','bend')
    touch=1. if not slow else .70
    # Late energy in a microphone can include other strings. Use this as
    # a soft ceiling on a single note, not a target to keep ringing forever.
    q=np.minimum.accumulate(np.clip(pred[6:],-20.,-5.))
    q=10**(.05*(q*touch+np.asarray([-.3,-.1,-.8])))
    a=min(edge,round(SR*(.013 if slow else .021)))
    length=min(len(y)-edge,round((.245 if slow else .203)*SR))
    level=power(y[max(0,edge-2784):max(2,edge-490)])
    start=edge-a
    out=y[:edge+length]
    # The remaining motion keeps its phase throughout the stop.
    last=max(0.,length/SR)
    t=[-a/SR,.011,.062,.125,.180,last]
    g=[1.,*q,q[-1]*.56,0.]
    for k,(l,h) in enumerate(((.043,.095),(.103,.164)),2):
        if length>=round(h*SR) and level>.0007:
            remain=power(y[edge+round(l*SR):edge+round(h*SR)])
            g[k]*=max(.92,min(1.38,(level/remain)**.76))
    control=[(s,v) for s,v in zip(t[:-1],g[:-1]) if s<last-.006]+[(last,0.)]
    time,v=zip(*control)
    out[start:]*=np.interp(ramp(a+length),np.multiply(time,SR)+a,v)
    # Empty or open strings have no fret release. Additional real noise is
    # intentionally absent on quick ornaments and most soft repeated notes.
    fret=m.pitch-OPEN[m.string]
    if (with_noise and 1<=fret<=13 and m.hold>.204 and m.kind in ('pick','vibrato','roll')
            and m.velocity>.22 and level>.0015 and (m.string<3 or pred[6]<-10.25 or m.velocity>.53)):
        take=(rr+fret+2*m.string)%5
        sound=bank.lifts[m.string,fret,take]
        amount=.056 if m.string<3 else .027
        amount*=min(1.,m.velocity*2.35)*(.81+.19*math.sin(1.71*m.pitch+rr*2.3))
        i=edge-round(.013*SR)
        n=min(len(sound),len(out)-i)
        out[i:i+n]+=amount*min(level,.075)*sound[:n]
    return out


class AcousticStrings(PlayingStrings):
    def __init__(self,seed=7,noise=True):
        super().__init__('nylon',seed,tone=board())
        self.predictor=decay()
        self.noise=noise
        self.previous=None
        self.moves=0

    def render(self,m,rr=0,prev=None):
        enabled=isinstance(m,Finger) and m.kind in STANDARD+LINK+('vibrato','bend')
        if not enabled or m.hold<.14 or m.pitch>OPEN[m.string]+13:
            return super().render(m,rr,prev)
        prior=self.previous
        gap=m.time-prior.time if prior else 1.30
        linked=m.kind in LINK
        pred=self.predictor.predict(m.string,m.pitch,m.hold,linked,gap)
        if m.kind in STANDARD:
            # The classic renderer starts fading at the hold marker. We need
            # the underlying string past that point in order to damp it once.
            y=super().render(replace(m,hold=min(2.45,m.hold+.245)),rr,prev)
            curve=self.bank.curves.get((m.string,m.pitch,m.take))
            if curve is not None:
                tip=self.bank.tips[m.string,m.pitch,m.take]
                level=m.velocity*max(.29,min(1.22,1.75*m.velocity+.12))
                y[:len(tip)]+=level*tip
                shape(y,m,pred,curve)
        else:
            y=super().render(m,rr,prev)
        return ring(y,m,pred,rr,self.bank,self.noise)

    def release_fingers(self,m,at):
        if not self.noise or not isinstance(m,Finger) or m.kind in NOISE or not m.pressed:
            return super().release_fingers(m,at)
        # A substantial change of position may also lift a *different*
        # finger early. One quiet release even if several strings are freed.
        pending=[]
        for s,(start,wave) in self.voices.items():
            old=self.history.get(s)
            if s==6 or s==m.string or not isinstance(old,Finger) or not old.pressed:continue
            if abs(old.pressed-m.pressed)<=4 or old.pressed>13:continue
            i=at-start
            if i<480 or m.time-old.time>=old.hold-.012 or i+round(.048*SR)>=len(wave):continue
            level=power(wave[max(0,i-1152):i])
            if level>.002:pending.append((level,s,i,old.pressed))
        super().release_fingers(m,at)
        if pending:
            level,s,i,fret=max(pending)
            start,wave=self.voices[s]
            tail=wave[i:]
            clip=self.bank.lifts[s,fret,(self.moves+2)%5]
            n=min(len(tail),len(clip))
            tail[:n]+=min(level,.065)*.092*clip[:n]*fade_in(n)[::-1]
            self.moves+=1

    def add(self,m):
        super().add(m)
        if isinstance(m,Finger) and m.kind not in NOISE:self.previous=m
