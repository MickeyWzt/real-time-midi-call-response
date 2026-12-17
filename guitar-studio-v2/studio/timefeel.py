"""Estimate an elastic clock from actual contact times; no quantization of input.

A pulse is a hypothesis. Use discreetly: a single attack is not a tempo
measurement, subdivisions need votes, and a weak hypothesis must not hold
a free-time phrase behind an invisible metronome.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

GRID=np.array([.125,1/6,.25,1/3,.5,2/3,.75,1.,1.25,4/3,1.5,5/3,1.75,2.,2.5,3.,3.5,4.,5.,6.])
COST=np.array([.113,.094,.054,.067,.012,.065,.047,0.,.072,.123,.033,.129,.084,.016,
               .101,.078,.12,.085,.126,.125])
CANDIDATES=np.arange(.296,.963,.004)
def _cycle(a):
    return a-np.rint(a)

def weighted_mid(x,w):
    order=np.argsort(x)
    return float(x[order[min(len(x)-1,int(np.searchsorted(np.cumsum(w[order]),w.sum()*.5)))]])

@dataclass(frozen=True)
class Feel:
    beat:float
    local:float
    reliable:float
    swing:float
    spread:float
    accent:tuple
    units:tuple
    residual:tuple
    position:float
    anchor:float
    gate:float
    recent:float
    motion:float
    density:float
    meter:int
    kind:str
    def describe(self):
        return dict(bpm=round(60/self.beat,2),recent_bpm=round(60/self.local,2),
                    confidence=round(self.reliable,3),swing=round(self.swing,3),
                    timing_width_ms=round(self.spread*1000,1),played_gate=round(self.gate,3),
                    anchor_s=round(self.anchor,4),median_ioi_s=round(self.recent,4),
                    pulse_trend=round(self.motion,4),meter_candidate=self.meter,feel=self.kind)

def candidate(times,preferred=None):
    t=np.asarray(times,dtype=float)
    if len(t)<2:return float(preferred or .55)
    io=np.diff(t)
    mask=(io>=.061)&(io<3.)
    io=io[mask]
    if len(io)<1:return float(preferred or .55)
    if len(io)>192:io=io[-192:]
    b=CANDIDATES
    # Compare both IOI and phase consistency in short overlapping spans.
    z=io[None,:]/b[:,None]
    i=np.searchsorted(GRID,z)
    left=np.maximum(0,i-1)
    right=np.minimum(i,len(GRID)-1)
    def distance(ix):
        return abs(z-GRID[ix])+.87*COST[ix]
    dist=np.minimum(distance(left),distance(right))
    elasticity=np.minimum(.207,dist)
    score=elasticity.mean(1)
    for length,c in ((2,.21),(4,.17),(8,.09)):
        if len(io)<length:continue
        span=(t[length:]-t[:-length])[-192:]
        err=abs(_cycle(span[None,:]/b[:,None]*2))*.5
        score+=c*np.minimum(.17,err).mean(1)
    score+=.014*abs(np.log(b/.545))**1.24+.007*(b>.865)
    if preferred:score+=.024*np.minimum(1.0,abs(np.log(b/preferred))*3.3)
    return float(b[score.argmin()])

def nested_pulse(gaps,acoustic):
    """Repeated syncopated pair occupying two main beats. The short
    interval is expressive, and may not be an even eighth note.
    """
    if acoustic is None or len(gaps)<5:return None
    g=gaps[-16:]
    pair=g[1:]+g[:-1]
    b=float(np.median(pair)*.5)
    if not .36<b<.94:return None
    share=np.minimum(g[:-1],g[1:])/pair
    if not .192<np.median(share)<.331 or np.mean(abs(share-np.median(share))<.046)<.74:return None
    if np.mean(abs(pair/(b*2)-1)<.055)<.74:return None
    if min(abs(v/b-1.) for v in (acoustic.period,acoustic.period*2,acoustic.alternative))>.07:return None
    return b

def groove(times,amplitude=None,durations=None,previous=None,*,acoustic=None):
    t=np.array(times,dtype=np.float64)
    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<0):
        raise ValueError('Contact times must be monotone')
    a=np.ones(len(t)) if amplitude is None else np.clip(np.array(amplitude,float),.2,2)
    d=np.full(len(t),.35) if durations is None else np.array(durations,float)
    prior=previous.local if isinstance(previous,Feel) and previous.reliable>.53 else previous
    if isinstance(prior,Feel):prior=None
    if len(t)==1:
        b=float(prior or np.clip(d[0]*.78,.46,.78))
        return Feel(b,b,.07,.5,.017,(1.,)*4,(),(),0.,t[-1],.81,b,0.,1.,4,'unmetered')
    b=candidate(t,prior)
    gaps=np.maximum(.005,np.diff(t))
    # A repeated long-short pair has a strong beat at the pair, even if
    # three unswung subdivisions would be an equally good local fit.
    if len(gaps)>=4:
        choices=[]
        for start in (0,1):
            part=gaps[start:]
            pairs=part[:len(part)//2*2].reshape(-1,2)
            if len(pairs)<2:continue
            sums=pairs.sum(1);r=pairs[:,0]/sums
            period=float(np.median(sums))
            if (.312<period<1.01 and .55<np.median(r)<.72 and np.mean(r>.549)>.68
                    and np.median(abs(r-np.median(r)))<.052 and np.median(abs(sums/period-1))<.085):
                choices.append((len(pairs),period))
        if choices:b=max(choices)[1]
    pattern=nested_pulse(gaps,acoustic)
    trust=.0
    if acoustic and len(gaps)>2:
        trust=float(np.clip((acoustic.confidence-.126)*2.83,0.,.94))
        # Fast pickups, or a few slow notes over a strummed backing, do
        # not by themselves redefine the beat. Use the whole waveform.
        hb=acoustic.period
        if prior and abs(hb/prior-1.)>.35 and abs(acoustic.alternative/prior-1)<.055 and trust<.79:
            hb=acoustic.alternative
        if trust>.3:b=hb
        elif abs(hb/b-1.)<.08:b=trust*hb+(1.-trust)*b
    if pattern:
        b=pattern
        trust=.95
    z=gaps/b
    idx=(abs(z[:,None]-GRID)+COST*.62).argmin(1)
    grid=GRID[idx]
    if pattern:
        # A consistently late offbeat is a performance choice. Decoding
        # each IOI independently could change just one eighth into a
        # triplet and push every following bar by 1/6 of a beat.
        # Preserve the actual offsets in residual, including their sign.
        recent=z[-16:]
        sums=recent[:-1]+recent[1:]
        linked=(abs(sums-2.)<.18)&(abs(np.diff(recent))>.51)
        use=np.r_[linked,False]|np.r_[False,linked]
        ideal=np.where(recent<1.,.5,1.5)
        keep=use&(abs(recent-ideal)<.22)
        grid[-len(recent):][keep]=ideal[keep]
    pulses=gaps/grid
    residual=gaps-b*grid
    recent=float(np.median(gaps[-8:]))
    # Prefer recent, well supported, long intervals over grace-note runs.
    weights=np.minimum(1.25,grid)**.85
    weights*=np.exp(-.5*(residual/(.075*b+.028))**2)
    weights*=np.where(np.abs(_cycle(grid*2))<.01,1.,.54)
    weights*=np.clip(1.-np.abs(np.log(pulses/b))/.37,.01,1.)
    weights=np.maximum(1.e-6,weights)
    local_w=weights*np.exp(-np.arange(len(gaps))[::-1]/3.)
    blend=.38*(1.-trust)
    b=(1.-blend)*b+blend*weighted_mid(pulses,weights)
    residual=gaps-grid*b
    # A new stable cluster of contacts overrides the previous tempo.
    tail=gaps[-min(5,len(gaps)):]
    stable_tail=len(tail)>=3 and np.median(abs(tail/np.median(tail)-1))<.09
    loc=.56*weighted_mid(pulses,local_w)+.44*float(np.average(pulses,weights=local_w))
    if stable_tail:
        near=float(np.median(tail))
        factor=min((.25,.5,1.,2.),key=lambda x:abs(math.log(near/x/b)))
        if .71<near/factor/b<1.32:loc=.75*near/factor+.25*loc
    if trust>.0:
        # Let a clear, newly established pulse overrule the previous bar.
        fixed=stable_tail and len(tail)>=4 and np.mean(abs(tail/np.median(tail)-1))<.043
        influence=trust*(.17 if fixed and abs(loc/b-1.)>.096 else .94)
        loc=loc*(1.-influence)+b*influence
    if pattern:loc=.82*pattern+.18*float(np.median((gaps[1:]+gaps[:-1])[-3:]))*.5
    loc=float(np.clip(loc,.79*b,1.28*b))
    trend=float(np.clip(math.log(loc/b),-.155,.155))
    # Infer swing only when the long-short pattern repeats on the same parity.
    swing=.5
    if len(gaps)>=4:
        evidence=[]
        for parity in (0,1):
            x=gaps[parity:]
            x=x[:len(x)//2*2].reshape(-1,2)
            good=abs(x.sum(1)/b-1)<.155
            if good.sum()<2:continue
            ratio=x[good,0]/x[good].sum(1)
            if np.mean(ratio>.551)>.66 and np.median(abs(ratio-np.median(ratio)))<.055 and np.median(ratio)<.73:
                evidence.append(float(np.median(ratio)))
        if evidence:swing=max(evidence)
    if swing>.54:
        pair_sum=gaps[:-1]+gaps[1:]
        k=np.flatnonzero((abs(pair_sum/b-1)<.14)&(abs(gaps[:-1]/pair_sum-swing)<.08))
        if len(k):
            grid[k]=.5;grid[k+1]=.5
            residual[k]=gaps[k]-b*swing;residual[k+1]=gaps[k+1]-b*(1.-swing)
            loc=float(np.median(pair_sum[k[-4:]]))*(1.-trust)+trust*b
            trend=float(np.clip(math.log(loc/b),-.155,.155))
    # Phase is local too. Keep downbeats stable through syncopated attacks.
    unwrapped=np.r_[0.,np.cumsum(grid)]
    recent_t=t[-9:]
    pw=np.exp(-np.arange(len(recent_t))[::-1]/3.7)*a[-len(recent_t):]**.33
    phase=(recent_t-recent_t[-1])/loc
    wrap=_cycle(phase*2)*.5
    if swing>.54:
        even=np.abs(_cycle(phase))<.20
        pw=pw*np.where(even,1.,.07)
    phi=float(np.average(wrap,weights=pw))
    anchor=float(t[-1]+np.clip(phi*loc,-.037,.045))
    phase_error=abs(_cycle(phase*2-phi*2))*.5
    err=abs(residual)/b
    # Odd and even subdivision accents, estimated without forcing 4/4.
    def strength(m):
        lane=np.floor(unwrapped+.22).astype(int)%m
        values=np.array([np.mean(a[lane==i]) if np.any(lane==i) else 1. for i in range(m)])
        return np.std(values),values
    v4,acc=strength(4);v3,acc3=strength(3)
    meter=4
    if len(t)>=9 and v3>.105 and v3>v4*1.34:
        meter,acc=3,acc3
    acc=tuple(map(float,np.clip(acc/np.mean(acc),.7,1.34)))
    error=float(.56*np.median(err)+.44*np.average(phase_error,weights=pw))
    reliable=float(np.clip(1-4.15*error,.08,.99)*min(1.,.18+.176*len(gaps)))
    if stable_tail:reliable=min(.97,max(reliable,.73))
    if len(gaps)<3:reliable=min(reliable,.31)
    width=float(np.clip(.61*np.percentile(np.abs(residual),55),.004,.043))
    gates=np.clip(d[:-1]/gaps,.11,1.35)
    gate=float(np.median(gates))
    kind=('unmetered' if reliable<.39 else 'swing' if swing>.54 else
          'elastic' if abs(trend)>.045 or width>.026 else 'steady')
    position=float(unwrapped[-1]%meter)
    if abs(_cycle(position))<.095:position=float(round(position)%meter)
    return Feel(float(b),loc,reliable,float(swing),width,acc,tuple(map(float,grid)),
                tuple(map(float,residual)),position,anchor,gate,recent,trend,
                float(np.clip(np.median(grid),.19,2.)),meter,kind)

def feel_from(events,previous=None,acoustic=None):
    return groove([g.t for g in events],[g.gain for g in events],[g.duration for g in events],
                  previous,acoustic=acoustic)

def next_entry(feel,after,*,protect=0.,manual=False):
    """Earliest suitable entry on the absolute recording clock, in seconds.
    'after' already includes recorded silence. Never add the same pause twice.
    """
    if manual:return after
    earliest=max(after,protect)
    b=feel.local
    if feel.reliable<.39:
        # Isolated plucks give almost no evidence for meter.
        return max(earliest,feel.anchor+min(1.55,max(.80,b*1.82,feel.recent*1.82)))
    phase=feel.position
    # Find a full pulse after the most recent offbeat, allowing a few ms of
    # driver lateness instead of slipping an entire beat every time.
    ref=feel.anchor-_cycle(phase)*b
    beats=max(0,math.ceil((earliest-ref-min(.022,b*.042))/b))
    return max(earliest,ref+b*beats)
