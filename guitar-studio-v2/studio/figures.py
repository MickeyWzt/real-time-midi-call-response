"""Expose interlocking voices and local changes of density to the generator.

A recurring fretted bass and a higher answer are a different question from
a line of adjacent melody notes. Likewise several light strokes leading into
a chord change carry information that a mean tempo estimate discards.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

def clusters(on):
    gate=np.r_[False,on,False].astype(int)
    edges=np.diff(gate)
    return tuple(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))

@dataclass(frozen=True)
class Figure:
    anchor:int|None
    strikes:int
    period:float
    reach:float
    weight:float
    fast:float
    units:float
    run:int
    contrast:float
    holes:tuple
    def describe(self):
        return dict(ground=self.anchor,group=self.strikes,cycle_in_beats=round(self.period,3),
                    contrast_semitones=round(self.reach,2),period_strength=round(self.weight,2),
                    pickup_spacing=round(self.fast,3),pickup_count=self.run,
                    density_contrast=round(self.contrast,3),rests=[round(v,3) for v in self.holes])

def analyse(events,intent):
    anchor=intent.pedal
    t=np.array([g.t for g in events])/intent.pulse
    pos=t-t[0];times=np.diff(pos)
    p=np.array([max(g.notes) for g in events])
    local=max(.17,float(np.median(times))) if len(times) else .74
    period=weight=reach=.0;strikes=run=0
    if anchor is not None:
        groups=clusters(p==anchor)
        repeats=[(a,b) for a,b in groups if b-a>=2 and b<len(p)]
        if len(repeats)>=2 and anchor<np.median(p[p!=anchor]):
            separate=np.diff([t[a] for a,b in repeats])
            cycle=float(np.median(separate))
            jitter=np.median(abs(separate-cycle))/cycle
            period=float(np.clip(cycle,1.42*local,6.))
            strikes=int(np.clip(np.rint(np.median([b-a for a,b in repeats])),1,5))
            height=np.sort(p[p>anchor]-anchor)
            reach=float(np.clip(.47*height[-min(len(height),2)]+.53*np.percentile(height,91),3.,15.))
            weight=float(np.clip(1.24-jitter*2.1,.0,1.)*min(1.,.23+.27*len(repeats)))
        elif anchor>np.median(p):
            # The high repeating note can be an open treble drone. Do not
            # force a bass answer or extrapolate through the top fret.
            anchor=None
    fast=contrast=.0
    sub=times[abs(times-local)<.47*local]
    if len(times)>=4 and intent.strummed:
        short=np.clip(np.percentile(times,22),.122,1.1)
        long=np.percentile(times,72)
        bound=np.sqrt(long*short)
        blocks=[(a,b) for a,b in clusters(times<bound) if b-a>=2 and
                (a==0 or times[a-1]>bound*1.06 or b==len(times) or times[b]>bound*1.06)]
        if blocks and short<long*.61:
            picks=np.concatenate([times[a:b] for a,b in blocks])
            fast=float(np.median(picks))
            run=int(np.clip(np.rint(np.median([b-a for a,b in blocks])),2,5))
            contrast=float(np.clip((long/max(.08,fast)-1.37)*.81,0.,1.)*
                           min(1.,.40+.32*len(blocks)))
    holes=[]
    if len(times)>=3:
        # Keep a gap or a catch of breath even if a different number of
        # melody notes leads into that gap.
        ratio=np.array([g.duration for g in events[:-1]])/(times*intent.pulse)
        for j in np.flatnonzero((times>1.34*local)&(ratio<.69)):
            holes.append(float(pos[j]/max(.01,pos[-1])))
    return Figure(anchor,strikes,period,reach,weight,fast,local,run,contrast,tuple(holes))

@dataclass
class Lines:
    figure:Figure
    boundary:np.ndarray
    rate:np.ndarray
    pressure:np.ndarray
    sweep:np.ndarray
    climax:np.ndarray
    length:float
    pitch:np.ndarray
    def groups(self,pos):
        f=self.figure
        phase=(pos-self.boundary)/self.rate
        number=np.floor(phase).astype(int)
        phase-=number
        high=np.clip(self.pressure,.31,.80)
        melodic=np.clip(np.minimum(phase-high,1.-phase)/.128+.45,0.,1.)
        # The last return is a musical choice; not all candidates finish on a pedal.
        emphasis=np.exp(-.5*((pos/self.length-self.climax)/.17)**2)
        peak=self.pitch*(.61+.43*emphasis)
        return melodic,peak,phase,number
    def rise(self,pos):
        f=self.figure
        near=self.sweep-pos
        play=(near>f.fast*.32)&(near<f.fast*(f.run+.42))
        return play*f.contrast
    def spacing(self,z,x,pos,progress):
        f=self.figure
        if f.weight>.16:
            high,peak,phase,segment=self.groups(pos)
            # Ground pulses are steadier than the interjections above them.
            regular=np.exp(-3.7*abs(np.log(x/max(.162,f.units))))
            z+=regular*(1.74-1.55*high[:,None])*f.weight
            z+=.91*f.weight*high[:,None]*(x<.81*f.units)
        if f.contrast>.04:
            near=self.sweep-pos
            pickup=self.rise(pos)
            rate=np.exp(-5.7*abs(np.log(x/max(.139,f.fast))))
            z+=pickup[:,None]*(5.9*rate-2.4*(x>f.fast*1.43))
            arrive=np.exp(-.5*((x-near[:,None])/(.071+f.fast*.19))**2)
            z+=1.37*arrive*pickup[:,None]
            approach=near-f.run*f.fast
            enter=(approach>f.fast*.78)&(approach<2.32)
            z+=enter[:,None]*f.contrast*2.43*np.exp(-.5*((x-approach[:,None])/.231)**2)
        if f.holes:
            nearest=np.min(abs(progress[:,None]-np.asarray(f.holes)),axis=1)
            closeness=np.exp(-.5*(nearest/.104)**2)
            z+=closeness[:,None]*(2.09*(x>1.31*f.units)-1.16*(x<.68*f.units))
    def ground(self,score,notes,prev,pos,answers,known,supported):
        f=self.figure
        if f.weight<=.16:return
        high,peak,phase,segment=self.groups(pos)
        ground=notes==f.anchor
        is_low=1.-high
        height=notes-f.anchor
        gap=abs(height-peak[:,None])
        desire=(height>2)&(known[notes%12]>.62)
        recent=np.asarray([sum(m.pitch==f.anchor for m in row[-max(1,f.strikes):]) for row in answers])
        passed=np.array([len(row) and row[-1].pitch>f.anchor+1 for row in answers],bool)
        left=(recent>=f.strikes)
        accent=np.exp(-.5*((pos/self.length-self.climax)/.147)**2)
        # Cost of a jump from a persistent bass is different from the same
        # interval in a melody. Two interlocking voices can be far apart.
        upper=np.clip(high*(.76+.24*passed)+.43*left,0.,1.)*f.weight
        lead=np.clip(.48+.72*accent+.09*left,.44,1.3)
        opening=upper*(3.77+3.42*lead)
        at_top=np.exp(-.5*(gap/2.26)**2)
        score+=opening[:,None]*at_top*desire
        score+=desire*(height>4)*upper[:,None]*(1.65+.92*supported)
        score-=ground*upper[:,None]*3.09
        score+=ground*(np.clip(is_low,.0,1.)*f.weight*(3.29+2.72*(prev==f.anchor)-2.81*left))[:,None]
        # Allow the melody to continue after a high point by step,
        # returning to the pedal bass through a separate hand movement.
        after=passed&(prev>f.anchor+5)
        line=(abs(notes-prev[:,None])<=3)&(notes!=prev[:,None])
        score+=line*after[:,None]*desire*(1.4+.47*supported)
        score+=ground*after[:,None]*f.weight*is_low[:,None]*2.44
    def assess(self,row):
        f=self.figure
        if len(row)<3:return .0
        points=np.array([m.pos for m in row])
        gaps=np.diff(points)
        bonus=.0
        if f.holes:
            long=points[:-1][gaps>=1.28*f.units]/max(1.,self.length)
            if len(long):
                distance=np.min(abs(long[:,None]-np.array(f.holes)),axis=0)
                bonus+=.77*np.mean(np.exp(-distance*4.3))
            else:bonus-=.33
        if f.weight>.16:
            p=np.array([m.pitch for m in row])
            strikes=clusters(p==f.anchor)
            heights=p[p>f.anchor]-f.anchor
            depth=max(heights,default=0)
            bonus-=.43*max(.0,.81*f.reach-depth)*f.weight
            bonus+=.35*(.72*f.reach<=depth<=1.29*f.reach)
            if len(heights)>2:
                # Several shapes of interjection, not the same loop.
                bonus+=.25*float(np.ptp(heights)>=4)
            if len(strikes)>1:
                bonus+=.31*f.weight*float(any(b-a>=2 for a,b in strikes))
            if len(row)>7 and len(strikes)<2:bonus-=1.07
            if len(row)>=5 and max([b-a for a,b in strikes],default=0)>f.strikes+1:bonus-=1.21
            landing=np.diff(p)
            internal=(p[:-1]!=f.anchor)&(p[1:]!=f.anchor)
            bonus-=.51*np.count_nonzero((abs(landing)>=7)&internal)
            bonus-=.76*float(len(heights)>=3 and np.mean(heights>6.)>.8)
        if f.contrast>.12:
            short=clusters(gaps<f.fast*1.52)
            burst=max([b-a for a,b in short],default=0)
            bonus+=f.contrast*(.62*float(burst>=2)-.23*abs(min(f.run,3)-burst))
            if len(row)>6:bonus-=.71*float(np.ptp(gaps)<f.fast*1.35)
        return float(bonus)

def plan(figure,arc,paths,length,rng):
    f=figure;n=len(paths)
    rate=np.full(n,max(1.,f.period))
    if f.weight>.16:
        # Differentiate a literal period from an approximate recurring idea.
        cycles=np.clip(np.rint(length/f.period),1,7)
        rate[:]=np.clip(.53*f.period+.47*length/cycles,.77*f.period,1.17*f.period)
    boundary=np.zeros(n)
    contrast=np.arange(n)%3==1
    boundary[contrast]=-rate[contrast]*.46
    boundary[np.arange(n)%4==2]=-f.units
    pressure=np.clip(rng.normal(f.strikes*f.units/max(.5,f.period),.097,n),.28,.69)
    climax=(np.argmax(arc.line,axis=1)+.5)/arc.line.shape[1]
    climax=np.clip(climax,.22,.76)
    peak=.40*arc.span+.60*f.reach
    sweep=np.zeros(n)
    for j,path in enumerate(paths):
        targets=np.arange(1,len(path)+1)*length/len(path)
        targets[-1]=max(length*.51,length-1.4)
        sweep[j]=targets[np.argmin(abs(targets-length*climax[j]))]
        sweep[j]=max(min(length-.56,round(sweep[j]*2.)*.5),f.fast*(f.run+.42))
    return Lines(f,boundary,rate,pressure,sweep,climax,length,peak)
