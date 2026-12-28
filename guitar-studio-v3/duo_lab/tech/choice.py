"""Choose a hand action for a note the duet model has already decided to play.

Evidence from the placement models is a prior. The last sounding string, the
other person's level of activity and a small ornament budget have veto power.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass,replace
from math import cos,pi
import numpy as np
from scipy.special import expit
from fy.instrument import OPEN, SR, Pluck
from fy.music import TRIADS
from fy.rhythm import Brush
from .touch import Finger, LINK, NOISE, finger, material
from .context import Moment, Sweep, direction, policy
from .phrasing import groove,gap_context
from .voicing import Line

def timed(n,kind,at,v=1.,h=1.,**kw):
    return finger(n,kind,time=at,velocity=float(np.clip(n.velocity*v,.063,.80)),
                  hold=float(np.clip(kw.pop('hold',n.hold*h),.052,2.1)),**kw)

def playable(grip):
    pressed=[n.pitch-OPEN[n.string] for n in grip if n.pitch!=OPEN[n.string]]
    return (len({n.string for n in grip})==len(grip) and
            (not pressed or (min(pressed)>0 and max(pressed)<=13 and max(pressed)-min(pressed)<=4)))

def harmonic(note,kind='natural'):
    openings=[12,19] if kind=='natural' else list(range(13,21))
    strings=[s for s,p in enumerate(OPEN) if (note.pitch-p) in openings]
    if not strings:return None
    s=min(strings,key=lambda s:abs(s-note.string))
    return finger(note,kind,string=s)

def ordered_grip(chord,hand,table,up):
    # Actual voicings from the training set, near the hand and below the lead.
    def cost(item):
        grip,weight=item
        pressed=[p-OPEN[s] for s,p in grip if p>OPEN[s]]
        fret=sum(pressed)/len(pressed) if pressed else 1.
        return (.28*abs(fret-hand.left)-.48*np.log1p(weight)
                +.24*max(0,grip[-1][1]-62)+.55*(grip[0][1]%12!=chord%12))
    shape=min(table[chord],key=cost)[0]
    return shape[-3:] if up else shape

def strum(chord,at,vel,hold,hand,table,rng,up=False,soft=False):
    shape=ordered_grip(chord,hand,table,up)
    times=hand.strokes[len(shape)]
    selected=times[np.all(np.diff(times,axis=1)*(-1 if up else 1)>=0,axis=1)]
    selected=selected[(selected.max(axis=1)>.012)&(selected.max(axis=1)<.047)]
    if not len(selected):return []
    offsets=selected[int(rng.integers(len(selected)))]
    notes=[]
    for (s,p),offset in zip(shape,offsets,strict=True):
        t=float(offset)
        level=min(.70,vel*(.93-.25*t/max(offsets))*(.87 if up else 1.))
        notes.append(Finger(at+t,s,p,level,max(.082,hold-t),(),
                         'mute' if soft else 'up' if up else 'down'))
    return sorted(notes,key=lambda n:n.time)

def tremolo(n,at,rng):
    # Repeat with separate attacks at the measured tremolo period. No LFO.
    period=material().gesture('tremolo',n.string,n.pitch,0,rng)[2]
    count=int(np.clip(round(n.hold/np.clip(period,.087,.144)),3,7))
    span=n.hold/count
    return [finger(n,'tremolo',time=at+j*span+(float(rng.uniform(-.004,.004)) if j else 0.),
                   velocity=min(.83,n.velocity*(1.-.31*j/count)*(.95, .77, .86, .81)[j%4]),
                   hold=min(.21,span*1.05)) for j in range(count)]

def fan(chord,at,v,hand,table,rng):
    strokes=[]
    for d,vol,up in [(0.,.59,False),(.072,.76,False),(.143,.87,False),(.251,.58,True)]:
        for m in strum(chord,at+d,v*vol,.21 if up else .096,hand,table,rng,up):
            strokes.append(replace(m,kind='fan'))
    return strokes

def in_between(top,lower,chord,at,gap,beat,rng):
    """Give the thumb a quiet, playable inner voice under a sustained note."""
    root,third,fifth=map(int,TRIADS[chord])
    target=54 if lower else 49
    options=[]
    for s in range(min(4,top.string)):
        for fret in range(0,11):
            p=OPEN[s]+fret
            if p%12 not in (root,third,fifth) or not 41<=p<=min(60,top.pitch-5):continue
            note=Finger(at,s,p,float(top.velocity*(.48 if lower else .56)),min(.56,gap*.96),(),'roll')
            if not playable([top,*lower,note]):continue
            if lower and p<=lower[0].pitch+3:continue
            merit=.19*abs(p-target)+.09*fret-(.7 if not lower and p%12==root else 0.)
            merit-=.37*(p%12!=top.pitch%12)
            options.append((merit+rng.uniform(-.31,.31),note))
    return min(options,key=lambda a:a[0])[1] if options else None

def turn(n,when,scale,rng):
    """A brief fretted upper neighbour and return, respecting the local key."""
    up=1 if scale[(n.pitch+1)%12] else 2
    if not scale[(n.pitch+up)%12] or n.pitch+up>OPEN[n.string]+13:return []
    d=float(np.clip(material().gesture('trill',n.string,n.pitch,0,rng)[2]/2.,.077,.116))
    return [timed(n,'pick',when,.98,hold=d*1.04),
            timed(n,'hammer',when+d,.84,pitch=n.pitch+up,source=n.pitch,hold=d*1.07),
            timed(n,'pull',when+2*d,.87,source=n.pitch+up,hold=max(.10,n.hold-2*d))]

@dataclass(frozen=True)
class Situation:
    at:float
    role:str
    beat:float
    phase:float
    human:int
    crowded:bool
    uncertain:bool
    taking:bool
    chord:int|None
    cadence:bool=False
    slot:int=-1
    bar:int=0
    section:int=-1
    span:float=0.
    scale:tuple=()
    peer_db:float=0.

class Player:
    def __init__(self,seed,hand,style='natural'):
        if style not in ('natural','fingerstyle','rhythm','simple'):
            raise ValueError(style)
        self.style=style
        self.rng=np.random.default_rng(6067+seed)
        self.hand=hand
        self.policy=policy()
        self.table=Brush().table
        self.history=deque(maxlen=12)
        self.strokes=deque(maxlen=18)
        self.recent=deque(maxlen=14)
        self.last=None
        self.role=None
        self.link_run=0
        self.lean=0.
        self.vol=1.
        self.decisions={}
        self.thumb=False
        self.aux_rng=np.random.default_rng(seed+627)
        self.line=Line()

    def clear(self):
        self.line.clear()
        self.last=None
        self.role=None
        self.history.clear()
        self.strokes.clear()
        self.recent.clear()
        self.link_run=0
        self.lean=0.
        self.vol=1.
        self.thumb=False

    def cooled(self,kind,now,delay):
        return now-self.decisions.get(kind,-1.e6)>=delay

    def connected(self,n,lower,when,context,p):
        prev=self.last
        if prev is None or prev.kind in NOISE+('natural','artificial','mute','tremolo','staccato','bend','fan'):
            return
        if context.taking or context.uncertain or self.link_run>=2:return
        gap=when-prev.time
        delta=n.pitch-prev.pitch
        if not (1<=abs(delta)<=10 and .082<=gap<.67 and gap<prev.hold+.062):return
        s=prev.string
        if not 0<=n.pitch-OPEN[s]<=13:return
        moved=replace(n,string=s)
        if not playable([*lower,moved]):return
        # No hand slide starts or ends on a nut. A strong metric arrival
        # often warrants a new attack, even if both notes fit on one string.
        strong=cos(2*pi*context.phase)>.84
        linked=p['link']+.044*self.rng.normal()-.065*self.link_run
        if (self.style=='fingerstyle' and context.role=='solo' and 5<=delta<=10
                and not lower and n.pitch-OPEN[s]>=9 and prev.pitch>OPEN[s] and gap<.49
                and self.cooled('tap',when,18.)):
            return timed(moved,'tap',when,.96,source=prev.pitch)
        if 2<=abs(delta)<=6 and min(n.pitch,prev.pitch)>OPEN[s] and gap>.162 and n.hold>.186:
            if (p['glide']>.112 and linked>.30 and self.cooled('slide',when,3.4)
                    and not context.crowded and self.link_run==0 and not lower):
                return timed(moved,'slide',when,.94,1.,source=prev.pitch)
        cutoff=(.495 if strong else .346) if context.role=='solo' else (.318 if strong else .245)
        # Upward links can carry a second accent. A run of descending
        # releases loses energy and benefits from a new finger attack.
        if delta>0:cutoff-=.054
        elif len(self.recent)>=3 and 'pull' in list(self.recent)[-3:]:cutoff+=.087
        if (abs(delta)<=3 and linked>cutoff-(.043 if context.crowded else 0.)
                and (not lower or abs(delta)<=2)):
            kind='hammer' if delta>0 else 'pull'
            return timed(moved,kind,when,.967 if kind=='hammer' else .92,1.,source=prev.pitch)

    def melodic(self,notes,c,p,when,scale,debug):
        n=max(notes,key=lambda o:o.pitch)
        bass=[m for m in notes if m!=n]
        lower=[timed(m,'pick',when,.82*scale,.94) for m in bass]
        if (self.style=='fingerstyle' and c.role=='solo' and c.section==2
                and lower and c.slot==0 and c.bar%4==1 and self.cooled('snap',when,16.)):
            lower[0]=replace(lower[0],kind='snap',velocity=.94*lower[0].velocity)
            self.decisions['snap']=when
        delay=float(self.rng.uniform(.008,.022)) if bass else 0.
        top=when+delay
        n=replace(n,velocity=float(np.clip(n.velocity*scale,.105,.76)))
        n=self.line.decide(n,lower,c,top,debug)
        linked=self.connected(n,lower,top,c,p)
        if linked is not None:return lower+[linked],linked.kind
        if c.taking or c.uncertain:
            return lower+[timed(n,'pick',top,.92,.89)],'pick'
        solo=c.role=='solo'
        on_fret=n.pitch>OPEN[n.string]
        clear=not c.crowded and not lower
        quiet=c.cadence or (solo and c.slot>=10 and c.bar%4==0)
        # The cyclic-motion head is not used here. It did not generalize to
        # the validation guitarist. Motion shape comes from measured curves.
        if clear and (quiet or solo and c.bar%4==0 and c.slot>=5 and n.hold>.59) and n.hold>=.42 and self.cooled('chime',when,12.):
            h=harmonic(n)
            if not h and self.style=='fingerstyle':h=harmonic(n,'artificial')
            if h and self.cooled('vibrato',when,1.2):
                return [replace(h,time=top,velocity=h.velocity*.93)],h.kind
        if (solo and clear and self.style=='fingerstyle' and n.hold>.54 and c.slot>=8 and
                not c.cadence and self.cooled('tremolo',when,17.)):
            return tremolo(n,top,self.rng),'tremolo'
        if (solo and clear and c.scale and self.style=='fingerstyle' and n.hold>.41
                and 2<=c.slot<=12 and self.cooled('trill',when,18.) and self.cooled('tremolo',when,4.)):
            notes=turn(n,top,c.scale,self.rng)
            if notes:return notes,'trill'
        if (solo and clear and c.section==2 and n.hold>.394 and not quiet and
                n.pitch-OPEN[n.string]>=3 and self.cooled('bend',when,18.) and self.cooled('slide',when,2.)):
            return [timed(n,'bend',top,.93,source=n.pitch-1)],'bend'
        if on_fret and n.hold>.494 and not c.crowded and (quiet or n.hold>.63) and self.cooled('vibrato',when,3.55):
            return lower+[timed(n,'vibrato',top,.965,depth=.96)],'vibrato'
        if not lower and p['short']>.237 and n.hold<.28 and not quiet:
            return [timed(n,'staccato',top,.92)],'staccato'
        return lower+[timed(n,'pick',top,1.,.91 if c.crowded else 1.)],'pick'

    def support(self,notes,c,p,when,scale,debug):
        ordered=sorted(notes,key=lambda n:n.pitch)
        first=ordered[0]
        if c.taking or c.uncertain:
            # Always leave space for the human's first melodic attack.
            return [timed(first,'pick',when,.94*scale,.85)],'pick'
        q=Sweep(when,c.chord)
        up_prob=float(self.policy.score('up',direction(q,self.strokes)))
        up=up_prob>.50
        self.strokes.append(Sweep(when,c.chord,up))
        debug['up']=round(up_prob,4)
        rhythm=self.style=='rhythm'
        if c.chord is not None and c.human<=(8 if rhythm else 5):
            shape=ordered_grip(c.chord,self.hand,self.table,up)
            # Score the proposed grip as well as the sparse original voicing.
            candidate=Moment(c.at,shape[-1][1],c.beat,c.phase,c.human,False)
            chance=.35*p['brush']+.65*self.policy.probabilities(candidate,self.history)['brush']
            debug['expanded']=round(chance,4)
            rest=.39 if rhythm else 1.74
            if (chance>(.074 if rhythm else .203) and self.cooled('brush',when,rest)
                    and (rhythm or c.human<=4 or not c.crowded)):
                level=float(min(.52,.96*scale*np.sqrt(len(notes)/3)*max(n.velocity for n in notes)))
                sweep=strum(c.chord,when,level,min(.49,first.hold),self.hand,self.table,self.rng,up)
                if sweep and playable(sweep):
                    # A quiet return is only eligible in the requested rhythm
                    # profile. Re-check for a new human onset before dispatch.
                    if (rhythm and not up and c.human<=6 and first.hold>.34
                            and self.cooled('reply',when,1.18)):
                        dt=.50*c.beat
                        score=float(self.policy.score('up',direction(Sweep(when+dt,c.chord),self.strokes)))
                        debug['return_up']=round(score,4)
                        if score>.53:
                            trail=strum(c.chord,when+dt,.68*level,min(.21,.58*dt),self.hand,self.table,self.aux_rng,True)
                            if trail:
                                debug['extra']='up'
                                self.decisions['reply']=when
                                sweep.extend(trail)
                    return sweep,'up' if up else 'down'
        if c.crowded:
            if p['short']>.10 and first.hold<1.15 and self.cooled('mute',when,1.):
                return [timed(first,'mute',when,1.16*scale,.87)],'mute'
            return [timed(first,'pick',when,.92*scale,.72)],'pick'
        if p['short']>.16 and first.hold<.65:
            return [timed(first,'mute',when,1.15*scale)],'mute'
        if len(ordered)>1 and c.human<=3 and first.hold>.414 and self.cooled('roll',when,1.32):
            out=[]
            interval=float(self.rng.uniform(.032,.059))
            for i,m in enumerate(ordered):
                out.append(timed(m,'roll',when+i*interval,scale*(.99-.1*i),.9))
            return out,'roll'
        return [timed(m,'pick',when+(m.time-c.at),scale,.91) for m in notes],'pick'

    def interleave(self,notes,c,when,kind,debug):
        """Color only free space inside our *own* solo, never a human rest."""
        previous=self.thumb
        self.thumb=False
        if c.span<.375 or c.chord is None or c.cadence or kind in ('natural','artificial','tremolo','trill','tap','bend'):
            return notes
        top=max(notes,key=lambda n:n.pitch)
        lower=[n for n in notes if n!=top]
        rhythm=self.style=='rhythm'
        project=self.style=='fingerstyle'
        length=c.span
        if (rhythm and c.slot==0 and c.section in (1,2) and length>.44
                and self.cooled('fan',when,16.) and kind=='pick'):
            sweep=fan(c.chord,when,top.velocity*.64,self.hand,self.table,self.aux_rng)
            if sweep and sweep[0].pitch<=top.pitch and max(z.pitch for z in sweep)==top.pitch and playable(sweep[:4]):
                self.decisions['fan']=when
                debug['extra']='fan'
                return sweep
        # Quantize a reply to a natural subdivision when possible.
        count=round(length*4/c.beat)
        dt=length*(count//2)/count if count>=2 else length*.50
        dt+=self.aux_rng.uniform(-.007,.007)
        if min(dt,length-dt)<.119:return notes
        pos=(c.slot+round(dt*4/c.beat))%16
        if ((project or rhythm) and pos in (0,4,8,12) and self.cooled('hand',when,3.4)
                and c.slot!=0 and c.section!=3 and kind=='pick'):
            action='kick' if pos in (0,8) else 'slap' if project else 'dead'
            if action=='slap' and top.hold>dt+.044:action='rim'
            if action=='dead' and top.hold>dt+.04:action='knock'
            self.decisions['hand']=when
            debug['extra']=action
            return notes+[Finger(when+dt,0,40,top.velocity*.52,.16,(),action)]
        x=gap_context(c.slot,length,c.beat,top.pitch,bool(lower),previous)
        score=float(expit(groove().predict('thumb',x)))
        debug['thumb']=round(score,4)
        if (c.bar%8 in (0,4) and c.slot>=6) or not self.cooled('thumb',when,.62):return notes
        if score+float(self.aux_rng.uniform(-.085,.085))<(.265 if project else .44):return notes
        inner=in_between(top,lower,c.chord,when+dt,length-dt,c.beat,self.aux_rng)
        if inner:
            self.decisions['thumb']=when+dt
            self.thumb=True
            debug['extra']='thumb'
            return notes+[inner]
        return notes

    def place(self,notes,c):
        if not notes:raise ValueError('no notes')
        if c.role!=self.role or self.last and c.at-self.last.time>2.35:
            self.clear()
        self.role=c.role
        current=Moment(c.at,max(n.pitch for n in notes),c.beat,c.phase,c.human,c.role!='support')
        p=self.policy.probabilities(current,self.history)
        debug={k:round(v,4) for k,v in p.items() if k!='motion'}
        # Unhurried drifts shared by all fingers. Never delay a handoff to
        # decorate it. Bounded positive offsets preserve causal scheduling.
        self.lean=.58*self.lean+float(self.rng.uniform(-.004,.004))
        self.vol=.65*self.vol+.35*float(self.rng.uniform(.89,1.10))
        # An unresolved handoff must never wait for a flourish. Between
        # handoffs, shifts and the player's beat can influence placement.
        spread=.0
        if c.role=='lead' and not (c.uncertain or c.crowded) and self.last:
            travel=abs(max(n.pitch for n in notes)-self.last.pitch)
            spread=.001*min(travel,6)+.0045*cos(2*pi*c.phase)
        when=c.at+(0. if c.taking else float(np.clip(.005+self.lean+spread,0.,.018)))
        scale=self.vol
        if c.role=='solo':
            scale*=.88 if c.cadence else 1.+.049*cos(2*pi*c.phase)
        if self.style=='simple':
            result=[finger(n) for n in notes]
            choice='pick'
        elif c.role=='support':result,choice=self.support(notes,c,p,when,scale,debug)
        else:
            result,choice=self.melodic(notes,c,p,when,scale,debug)
            if c.role=='solo':
                result=self.interleave(result,c,when,choice,debug)
                if debug.get('extra')=='fan':choice='fan'
        self.link_run=self.link_run+1 if choice in LINK else 0
        self.decisions[choice]=when
        if choice in ('natural','artificial'):self.decisions['chime']=when
        if choice in ('up','down'):self.decisions['brush']=when
        self.history.append(current)
        self.last=result[-1] if choice=='trill' else max(result,key=lambda n:(n.pitch,n.time))
        if c.role!='support':
            if self.last.kind in ('artificial','natural','fan'):
                self.line.clear()
            else:self.line.past.append(self.last)
        self.recent.append(choice)
        return sorted(result,key=lambda n:n.time),choice,debug
