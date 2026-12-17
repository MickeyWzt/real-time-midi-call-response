"""Plan a moving phrase from a conditional gesture flow.

A candidate has its own density and accent trajectory, with bursts and
breathing distributed over the whole phrase. Beat attraction applies to
absolute positions; rounding every gap independently changes the tempo.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import rhythm

def history(events):
    x=np.zeros((rhythm.PAST,7),'f')
    valid=np.zeros(rhythm.PAST,bool)
    for i,g in enumerate(events[::-1][:rhythm.PAST]):
        x[-i-1]=[g.t,g.duration,g.gain,max(g.notes),len(g.notes),
                 (1 if g.up else -1) if g.up is not None else 0,min(g.notes)]
        valid[-i-1]=True
    x[valid,0]-=x[-1,0]
    x[valid,2]/=max(.07,np.median(x[valid,2]))
    return x,valid

def samples(events,beat,count,length,rng,steps=8):
    h,mask=history(events)
    n=len(count)
    pulse=np.full((n,1),beat,'f')
    x,v=rhythm.condition(np.broadcast_to(h,(n,*h.shape)),
              np.broadcast_to(mask,(n,*mask.shape)),pulse,np.array(length,'f').reshape(n,1),count[:,None])
    w=rhythm.weights()
    setup=rhythm.setup(x,np.broadcast_to(mask,(n,len(mask))),v,count[:,None],w)
    y=rng.standard_normal((n,rhythm.FUTURE,rhythm.Z),dtype=np.float32)
    for j in range(steps):y+=rhythm.velocity(y,(j+.24)/steps,setup,w)/steps
    return y

def grid_points(f):
    values=np.asarray(f.units)
    clean=abs(values-np.round(values))>.08
    triple=abs(values*3.-np.round(values*3.))<.12
    third=len(clean)>=3 and (np.sum(clean&triple)>=2 and np.mean(clean&triple)>.28)
    sixteenth=(values.min(initial=2.)<.435 or
           np.count_nonzero(abs(values*2.-np.rint(values*2.))>.31)>=2)
    # A compound meter and an asymmetric subdivision should not receive
    # a second swing offset when the hand interpreter later adds accents.
    if f.swing>.541 and not third:
        units=[0.,.5] if not sixteenth else [0.,.25,.50,.75]
        return np.array([u+(f.swing-.5)*max(.0,1.-abs(u-.5)*2.) for u in units])
    return np.arange(3)/3. if third else np.arange(4)/4. if sixteenth else np.array([0.,.5])

def clock(initial,length,minimum,f,points,weight):
    """Project cumulative attacks to a pulse, with soft bounds and no drift."""
    raw=initial.astype('d').copy()
    extra=max(.016,length-minimum*len(raw))
    raw=np.maximum(minimum+.008,raw)
    for _ in range(3):
        raw=raw*(length/np.sum(raw))
        raw=np.maximum(minimum,raw)
    free=np.maximum(raw-minimum,.0001)
    base=minimum+extra*free/free.sum()
    played=np.cumsum(base)[:-1]
    if not len(played):return base
    grid=(np.arange(0,int(np.ceil(length))+1)[:,None]+points).reshape(-1)
    nearest=grid[np.abs(played[:,None]-grid).argmin(1)]
    # The lead hand can be elastic. A distant, uncertain grid is never
    # allowed to erase a fast figure.
    diff=nearest-played
    amount=(.16+.79*f.reliable)*weight
    amount*=np.clip(1.14-abs(diff)*1.34,.18,1.)
    offset=np.clip(diff*amount,-.49*(base[:-1]-minimum),.49*(base[1:]-minimum))
    out=np.diff(np.r_[0.,played+offset,length])
    return out

def gates_of(events):
    time=np.array([g.t for g in events])
    span=np.array([g.duration for g in events[:-1]])
    d=np.diff(time)
    return d.clip(.052),np.clip(span/d.clip(.052),.061,1.4)

def signature(gap,rings,power):
    """Order-independent controls, plus a measure of consecutive runs."""
    gap=np.asarray(gap)
    ioi=np.log(gap.clip(.048))
    gate=np.array(rings).clip(.058,1.3)
    flow=np.minimum(1.,np.maximum(0.,(gate-.66)*3.5))
    led=np.asarray(power,dtype='f')
    fast=gap<np.maximum(.13,np.median(gap)*.73)
    count=np.max(gap)/max(.081,np.mean(gap))
    edge=np.diff(ioi)
    return np.array([np.std(ioi),np.ptp(ioi),np.mean(flow),np.std(gate),
                np.log(max(.07,np.median(gate))),np.log(max(.10,1.-np.mean(gate.clip(.0,1.)))),
                np.log(count),np.std(np.log(np.maximum(.18,led))),
                np.mean(abs(edge)) if len(edge) else 0.,
                np.sum(fast[1:]&fast[:-1])/len(fast)])

@dataclass(frozen=True)
class Clock:
    count:np.ndarray
    gaps:np.ndarray
    gates:np.ndarray
    power:np.ndarray
    motion:np.ndarray
    width:np.ndarray
    quality:np.ndarray
    flow:np.ndarray
    duration:float
    use:np.ndarray
    def describe(self,j):
        n=self.count[j]
        return dict(active=bool(self.use[j]),size=int(n),available=round(float(self.duration),3),
               iois=self.gaps[j,:n].round(4).tolist(),weight=round(float(self.quality[j]),3))

def propose(events,intent,length,pace,mode,seed,n):
    beat=intent.feel.local
    if intent.support or len(events)<3:return None
    gaps,rings=gates_of(events)
    target=signature(gaps,rings,[g.gain for g in events])
    want=len(events)*length/((np.sum(gaps)+min(beat*1.65,events[-1].duration))/beat)
    # A sustained phrase can be a small number of gestures. Do not fill
    # its rests with notes just because the requested duration is long.
    default=.37*length/pace+.63*want
    if mode=='space':default=min(default,.7*want+.52)
    if intent.role=='groove':default=.67*want+.33*len(events)
    rng=np.random.default_rng([73311,int(seed),intent.turn])
    if default>rhythm.FUTURE*1.3:return None
    density=np.exp(rng.normal(-.018,.161,n).clip(-.32,.29))
    count=np.clip(np.rint(default*density).astype(int),3,rhythm.FUTURE)
    if len(events)<=4:count=np.clip(count,3,5)
    maximum=max(3,int(length*beat/.103))
    count=np.minimum(count,maximum)
    values=samples(events,beat,count,np.full(n,length,'f'),rng)
    g=np.zeros((n,rhythm.FUTURE),'d')
    q=np.zeros(n)
    vel=np.ones_like(g);ring=np.ones_like(g)
    motion=np.clip(2.94*np.sinh(values[:,:,3].clip(-2.,2.)),-11.,11.)
    width=np.exp(((values[:,:,4]+.67)/1.38).clip(.0,1.792))
    points=grid_points(intent.feel)
    steady=np.std(np.log(gaps))<.163 and intent.feel.reliable>.54
    shape=np.maximum(.103 if intent.strummed else .081,min(.206,np.percentile(gaps,12)*.59))
    rawpower=np.log(np.maximum(.14,[v.gain for v in events]))
    pwidth=np.clip(np.std(rawpower),.105,.38)
    sounding=rings.mean()
    attached=(rings>=.87).mean()
    staccato=(rings<=.55).mean()
    allow=np.arange(n)%6!=5
    from . import inflection
    guide=inflection.learn(events,intent)
    for j,size in enumerate(count):
        s=values[j,:size]
        # Samples occupy the requested number of beats, including a last
        # event that gives a cadence room to sound.
        z=(s[:,0].astype('d')-.77)*.87
        z=z.clip(-3.10,1.26)
        # Adjust spread without transferring individual spacings. Allow
        # occasional rhythmic contrast even after near-constant playing.
        deviation=np.std(z)
        spread=np.clip(.82*target[0]+.075,.113,.97)
        if steady and j%4!=2:spread=.083
        if j%4==3:spread*=1.28
        z=(z-z.mean())*np.clip(spread/max(deviation,.024),.34,1.98)
        z=np.exp(z)
        if size>3:z[-1]=max(z[-1],.77*np.median(z))
        d=z/z.sum()*length
        if guide and j%6!=4:
            d=guide.develop(d,length,j)
        minimum=min(shape/beat,.67*length/size)
        part=clock(d,length,minimum,intent.feel,points,
                   .52 if intent.feel.kind=='unmetered' else 1.04)
        if guide and j%5<4 and intent.feel.kind=='steady':
            part=guide.opening(part,minimum)
        # A gate is the stopping time, not an IOI. Adapt the proportion
        # of stopped and connected notes to an unusually detached player.
        gate=np.exp(((s[:,1]-.58)*.65).clip(-2.6,.31)).astype('d')
        rank=np.argsort(np.argsort(gate))
        amount=np.clip(.16+.09*len(gaps),.2,.74)
        shape_ref=np.quantile(rings,(rank+.5)/size)
        gate=np.exp((1.-amount)*np.log(gate)+amount*np.log(shape_ref))
        moving=part*beat<np.clip(.81*np.median(gaps),.16,.32)
        connect=(moving&(attached>.32)&(gate>.64))
        gate[connect]=np.maximum(.94,gate[connect])
        if attached>.74:
            gate[gate>.79]=np.maximum(.936,gate[gate>.79])
        elif staccato>.6:gate[gate<.65]*=.88
        if np.max(part)>=1.92*np.median(part) and target[0]>.34 and intent.ringing<.8:
            i=np.argmax(part[:-1])
            gate[i]=min(gate[i],.28+.47*sounding)
        power=s[:,2].astype('d')/3.22
        power-=np.median(power)
        power*=np.clip(pwidth/max(.042,np.std(power)),.58,1.73)
        power=np.exp(power.clip(-.91,.48))
        onset=signature(part[:-1]*beat,gate[:-1],power)
        loss=np.abs(target-onset)@np.array([1.18,.31,.91,.71,.26,.27,.54,.27,.31,.76])
        # An answer may develop a gesture. Penalise a literal retiming of
        # the same events and avoid copying the largest breath wholesale.
        if size==len(events) and size>=4:
            same=np.mean(abs(np.log(gaps/part[:-1]/beat)))
            if same<.062 and not steady:loss+=.36
        if min(part)*beat<.071:loss+=2.
        if np.max(part[:-1])*beat>2.15 and max(gaps)<1.3:loss+=1.15
        q[j]=-loss
        g[j,:size]=part
        vel[j,:size]=power
        ring[j,:size]=gate.clip(.086,1.22)
    return Clock(count,g,ring,vel,motion,width,q,target,length,allow)
