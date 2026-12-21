"""Causal beat phase and melodic memory for the local rehearsal."""
from collections import deque
import numpy as np

class Pulse:
    """Detect accents at 10 ms and fit a pulse to recent inter-onset intervals."""
    def __init__(self):
        self.envelope=deque([-90.]*6,maxlen=6)
        self.attacks=deque(maxlen=14)
        self.peak=-90.
        self.period=None
        self.locked=False
        self.phase=0.
        self.conf=0.
        self.grid=np.arange(.38,.971,.005)

    def push(self,x,now):
        rms=10*np.log10(1e-10+(x.reshape(4,-1)**2).mean(axis=1))
        for i,level in enumerate(rms.tolist()):
            t=now-.04+.01*i
            self.peak=max(self.peak-.065,level)
            rise=level-min(self.envelope)
            self.envelope.append(level)
            if self.attacks and t-self.attacks[-1]<.135:continue
            if level<max(-55.,self.peak-22) or rise<7.5:continue
            self.attacks.append(t)
            self.estimate()
        if self.attacks and now-self.attacks[-1]>1.45:
            self.locked=False
            self.attacks.clear()
            self.period=None

    def estimate(self):
        if len(self.attacks)<4:return
        times=np.array(self.attacks)
        tail=times[-1]-times[-8:][::-1]
        distances=tail[1:,None]
        dt=self.grid[None,:]
        cells=np.maximum(1,np.rint(distances*2/dt))
        error=np.abs(distances-.5*cells*dt)
        # Reward pulses supported by older attacks, including offbeat strums.
        affinity=np.exp(-.5*(error/.034)**2)
        weights=np.exp(-.22*np.arange(len(distances)))[:,None]
        aligned=(affinity*weights*(1.-.17*(cells%2))).sum(0)/weights.sum()
        iois=np.diff(times[-6:])[::-1,None]
        exact=np.exp(-.5*((iois-dt)/.041)**2)
        salience=(exact*weights[:len(iois)]).sum(0)/weights[:len(iois)].sum()
        score=aligned+.23*salience
        if self.period is not None:
            score+=.033*np.exp(-.5*((self.grid-self.period)/.05)**2)
        k=int(np.argmax(score))
        best=self.grid[k]
        # Reacquire after three consistent beats, even when the prior tempo differs.
        recent=iois[:3,0]
        if np.ptp(recent)<.055 and .38<np.mean(recent)<.97:
            new=float(np.mean(recent))
            if abs(best-new)>.045:
                best=new
                k=int(np.argmin(abs(self.grid-new)))
        self.conf=float(aligned[k])
        close=error[:,k]<.05
        self.locked=bool((self.conf>.54 and close.sum()>=3) or
                        (close[:3].all() and self.conf>.43))
        if self.locked:
            z=np.r_[0.,cells[close,k]/2]
            age=tail[np.r_[True,close]]
            # Least-squares on conforming onsets only, including current phase.
            slope=float(np.sum((z-z.mean())*(age-age.mean()))/np.sum((z-z.mean())**2))
            self.period=float(np.clip(slope,best-.02,best+.02))
            self.phase=float(times[-1]-np.mean(age-z*self.period))

    def error(self,t):
        if not self.locked:return None
        unit=self.period*.5
        d=t-self.phase
        return d-round(d/unit)*unit

class Motif:
    """Retain reliable single-pitch runs. No future key or pitch labels."""
    def __init__(self):
        self.notes=deque(maxlen=14)
        self.last=-100.
        self.pitch=None
        self.stable=0
        self.hint=[]
        self.repeat=False

    def push(self,t,heard,role,active):
        if not active or role>.40:
            self.stable=0
            return
        p=int(np.argmax(heard))
        if heard[p]<.76 or np.count_nonzero(heard>.69)>2:
            self.stable=0
            return
        if self.pitch!=p:
            self.stable=0
        self.pitch=p
        self.stable+=1
        if self.stable!=2:return
        if not 49<=40+p<=79:return
        if self.notes and self.notes[-1][1]==p+40 and t-self.last<1.1:return
        if t-self.last<.14:return
        if t-self.last>1.45:self.notes.clear()
        self.last=t
        self.notes.append((t,40+p))

    def prepare(self,now):
        self.hint=[]
        self.repeat=False
        if len(self.notes)<4 or now-self.last>1.65:return
        phrase=list(self.notes)
        p=np.array([n for t,n in phrase])
        # Prefer a complete repeated four-note idea over incidental transition notes.
        for end in range(len(p),max(7,len(p)-3),-1):
            if np.array_equal(p[end-8:end-4],p[end-4:end]):
                phrase=phrase[end-4:end]
                self.repeat=True
                break
        m=phrase[-4:]
        d=np.diff([a[1] for a in m])
        if np.max(abs(d))>9 or np.count_nonzero(d)<2:return
        if not self.repeat and (m[-1][0]-m[0][0]>2.7 or np.max(abs(d))>7):return
        self.hint=d.tolist()
