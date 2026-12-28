"""A bounded-memory guitar solo. Form is procedural, articulation and contour
use the trained playing profile, interval prior and phrase GRU. No playback loop."""
from collections import deque
from dataclasses import replace
import numpy as np
from fy.music import SCALES,TRIADS,NAMES

# Positions in sixteenths within one 4/4 bar. These are timing constraints,
# not fixed pitch sequences. The odd bars can answer or vary a previous idea.
VERSE=((0,4,6,8,12),(0,3,6,10,12,14),(0,2,4,8,10,12),(0,6,8,11,12),
       (0,2,6,8,12,14),(0,4,7,8,10,14),(0,4,6,10,12),(0,3,4,8,12))
LIFT=((0,2,4,6,9,10,12),(0,3,4,6,8,12,14),(0,4,6,8,10,11,14),
      (0,2,5,6,8,10,12,14),(0,2,4,6,8,10,14),(0,3,6,8,11,12,14))
REPLY=((0,4,8,10),(0,3,6,8,12),(0,6,8,10,12),(0,4,6,10),(0,6,8,12),(0,4,10,12))
LAND=((0,2,4,8),(0,4,6,8),(0,6,8),(0,4,8,10),(0,2,6,8,10))
MAJOR=((0,4,5,3,0,1,4,0),(5,2,3,0,1,5,4,0),(3,4,2,5,1,3,4,0),(0,2,5,3,1,4,0,0))
MINOR=((5,3,0,4,5,1,2,5),(5,2,3,0,1,5,4,5),(3,4,5,2,3,1,4,5),(5,0,3,4,1,2,5,5))
SCALE=(0,2,4,5,7,9,11)

def tonal_center(colour,chords):
    """Estimate the diatonic collection, then choose its major or minor centre."""
    v=np.asarray(colour,float)
    v=v/(v.sum()+1.e-8)
    hist=np.bincount(chords,minlength=24).astype(float)
    hist/=max(hist.sum(),1.)
    roots=np.arange(12)
    key=int(np.argmax(SCALES@v+.087*v+.12*hist[:12]+.085*hist[12+(roots+9)%12]))
    m=(key+9)%12
    minor=hist[12+m]+.12*v[m]>hist[key]+.12*v[key]+.045
    return key,bool(minor)

def chord_for(key,degree):
    return int((key+SCALE[degree])%12+12*(degree in (1,2,5)))

def label(chord):
    return NAMES[chord%12]+('m' if chord>=12 else '')

class Solo:
    def __init__(self,seed,style,first,period,colour,chords,phrase,volume,hands,motion):
        self.seed=int(seed)
        self.rng=np.random.default_rng(seed)
        self.hands=hands
        self.hands.left=3
        self.motion=motion
        self.motion.h.fill(0.)
        self.style=style
        self.key,self.minor=tonal_center(colour,chords)
        self.tonic=chord_for(self.key,5 if self.minor else 0)
        self.harmony=(MINOR if self.minor else MAJOR)
        self.known=np.array(colour,dtype=float)+.35*SCALES[self.key]
        self.known/=self.known.max()+1.e-7
        self.initial=next((j for j in reversed(chords) if j in
                           [chord_for(self.key,i) for i in range(6)]),self.tonic)
        self.pool=np.array([p for p in range(57,77) if SCALES[self.key,p%12]])
        self.gaps=deque([period*.50],maxlen=6)
        self.level=0.
        self.grid=float(np.clip(period,.405,.90))
        self.first=self.when=self.bar_start=first
        self.last=first-self.grid
        self.bar=-1
        self.line=[]
        self.loud=volume
        self.motif=[]
        if len(phrase)>=3:
            d=np.diff(phrase[-5:])
            self.motif=[int(np.sign(v)*min(4,abs(v))) for v in d if v]
        self.begin()

    def begin(self):
        self.bar+=1
        i=self.bar%8
        cycle=self.bar//8
        if i==0:
            self.part=cycle%4
            self.route=list(self.harmony[self.part])
            if cycle>3 and self.rng.random()<.75:
                self.route[1:5]=self.harmony[int(self.rng.integers(4))][1:5]
            if cycle>0 or len(self.motif)<2:
                self.motif=self.rng.choice([-4,-3,-2,2,3,4],size=4,
                    p=[.08,.17,.25,.25,.17,.08]).tolist()
                if abs(sum(self.motif))>7:self.motif[2]*=-1
            self.call={}
        self.chord=chord_for(self.key,self.route[i])
        if not self.bar:self.chord=self.initial
        self.beat=self.grid*(1.+(.045 if i==7 else .016 if i==3 else -.012 if i in (1,4) else 0.))
        bank=LAND if i==7 else REPLY if i in (3,6) or self.part==3 else LIFT if self.part==2 else VERSE
        if i==2 and self.part!=2:self.cells=self.question
        else:self.cells=bank[int(self.rng.integers(len(bank)))]
        if i==0:self.question=self.cells
        self.index=0

    def pitch(self,slot,cadence):
        p=self.pool
        triad=TRIADS[self.chord]
        tone=np.zeros(12)
        tone[triad]=1
        prob,shape=self.motion.predict(tone,self.known,self.line,self.when-self.last)
        last=self.line[-1] if self.line else 65
        prev=self.line[-2] if len(self.line)>1 else last
        dist=p-last
        movement=self.hands.intervals[1+int(np.sign(last-prev)),int(self.when-self.last>.35)]
        s=.33*prob[np.clip(dist+12,0,24)]+.24*np.log(.0001+movement[np.clip(dist+8,0,16)])
        center=(65,67,70,64)[self.part]+(2 if self.bar%8==4 else 0)
        s-=.09*abs(p-center)+.21*np.maximum(0,abs(dist)-4)+1.7*(abs(dist)>8)
        s-=(3.8 if slot else 1.7)*(dist==0)
        if len(self.line)>2:s-=.72*(p==prev)
        if len(self.line)>4:s-=1.20*(p==self.line[-3])*(last==self.line[-4])
        strong=slot in (0,8) or self.index==len(self.cells)-1
        s+=np.isin(p%12,triad)*(2.4 if strong else .58)
        if slot==0:s-=6.*(~np.isin(p%12,triad))
        if self.index>0:
            want=self.motif[(self.index-1)%len(self.motif)]
            if self.bar%4 in (1,3):want=-want
            s+=.62*(np.sign(dist)==np.sign(want))-.12*abs(dist-want)
            if self.bar%8==2 and self.index in self.call:
                s+=1.85*(dist==self.call[self.index])
        if cadence:
            s+=7.*(p%12==triad[0])
            s-=.25*abs(p-65)
        pick=int(p[np.argmax(s+self.rng.gumbel(size=len(p))*.48)])
        if self.bar%8==0:self.call[self.index]=pick-last
        self.line=(self.line+[pick])[-12:]
        return pick,shape

    def note(self):
        slot=self.cells[self.index]
        t=self.when
        end=self.index+1==len(self.cells)
        closing=end and self.bar%8==7
        nxt=self.bar_start+self.beat*(4. if end else self.cells[self.index+1]*.25)
        if not end:nxt+=float(self.rng.uniform(-.009,.009))
        span=nxt-t
        pitch,(pace,sustain,force)=self.pitch(slot,closing)
        accent,drop=self.style.accent_and_release(list(self.gaps),self.level,span,self.rng)
        self.level=accent
        dynamic=(.90,1.,1.07,.81)[self.part]*(1+.05*np.sin(self.bar*1.52))
        drive=self.loud*dynamic*10**(.46*accent/20)*(.91+.18*float(force))
        drive*=1.09 if slot==0 else .86 if end else .96
        hold=span*(.96-.018*min(14,drop))*(.92+.17*float(sustain))
        if closing:hold=span*.91
        if end and not closing:hold*=.86
        hold=float(np.clip(hold,.105,1.85))
        pitches=[pitch]
        # The thumb can punctuate a downbeat without a separate looping track.
        # Use the actual playable left-hand spread. Always keep the melody.
        bass=None
        if slot==0 or closing:
            bass=40+(int(TRIADS[self.chord,0])-40)%12
        elif slot==8 and (self.bar+self.part)%3==1 and pitch>=62:
            bass=43+(int(TRIADS[self.chord,2])-43)%12
        if bass is not None and pitch-bass>=7:
            pitches=[bass,pitch]
        amp=float(np.clip(drive,.22,.70))
        notes=self.hands.play(t,pitches,amp,hold,True)
        if not any(n.pitch==pitch for n in notes) and bass is not None and pitch-bass>=19:
            notes=self.hands.play(t,[bass+12,pitch],amp,hold,True)
        if not any(n.pitch==pitch for n in notes):notes=self.hands.play(t,[pitch],amp,hold,True)
        if len(notes)==2:
            low,top=sorted(notes,key=lambda n:n.pitch)
            notes=[replace(low,time=t,velocity=float(low.velocity*.79),hold=min(1.30,self.beat*1.63),bend=()),
                   replace(top,velocity=float(top.velocity*1.16),time=float(t+.012))]
        # Avoid an extended tail over an unrelated new harmony.
        info=dict(bar=self.bar+1,slot=slot,chord=label(self.chord),density_section=self.part,
                  cadence=closing,top=pitch,tempo=round(60/self.beat,2))
        self.gaps.append(span)
        self.last=t
        self.when=nxt
        if end:
            self.bar_start=nxt
            self.begin()
        else:self.index+=1
        return notes,info
