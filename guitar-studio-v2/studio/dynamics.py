"""Pick strength, the back of a note, and sympathetic vibration on release."""
from dataclasses import dataclass
import math
import numpy as np
from scipy import signal,ndimage

HEADROOM=.151

def playback_gain(raw_level):
    """Match the input to the same active level ceiling as the answer.
    Applies only to the combined monitor mix. Never boost the live player.
    """
    return min(1.,HEADROOM/max(.00001,raw_level))

@dataclass(frozen=True)
class Damping:
    tail:float=.0          # residual RMS of a stopped string / RMS of attack
    decay:float=.086       # 1/e time in seconds
    release:float=.026     # stop width
    scatter:float=.13
    attack:float=.0
    touches:int=0
    late:float=.0
    late_count:int=0
    def describe(self):
        return dict(tail_db=round(20.*math.log10(max(1.e-4,self.tail)),1),
                measured_stops=self.touches,stop_ms=round(self.release*1000,1),
                decay_ms=round(self.decay*1000,1),accent_width=round(self.scatter,3),
                late_stops=self.late_count,late_level_db=round(20*math.log10(max(.0001,self.late)),1) if self.late_count else None)

def measure(y,sr,events):
    step=round(.005*sr)
    n=len(y)//step
    if n<12:return Damping()
    level=np.sqrt(np.mean(y[:n*step].reshape(n,step)**2,1)+1.e-11)
    soft=np.sqrt(ndimage.uniform_filter1d(level.astype('d')**2,4).clip(1.e-11))
    ratio=[];times=[];later=[];strength=[];contact=[];tails=[]
    for i,g in enumerate(events[-42:]):
        a=round(g.t*sr/step)
        k=round((g.t+g.duration)*sr/step)
        last=min(len(soft),round(events[-42:][i+1].t*sr/step)-6 if i+1<min(42,len(events)) else len(soft))
        head=soft[a:min(a+27,k,last)]
        if len(head)<6 or max(head)<.0001:continue
        v=np.percentile(head,64)
        strength.append(np.log(max(.000001,v)))
        contact.append(np.mean(head[:3])/v)
        if k-a<14 or last-k<17:continue
        if last-k>=36:
            # The lower quartile is less sensitive to another unpitched
            # tap or a finger squeak in the middle of the measured rest.
            trough=np.percentile(soft[k+24:min(k+53,last)],27)
            tails.append(trough/v)
        # Duration estimates end when the string already crosses a low gate.
        # Look back to find the slope into that gate, not to create an echo.
        stack=soft[max(a+4,k-24):k]
        high=np.flatnonzero(stack>v*.51)
        if not len(high):continue
        width=(len(stack)-high[-1])*step/sr
        if width>.09:continue
        times.append(width)
        early=np.median(soft[k+4:min(k+14,last)])
        ratio.append(early/v)
        if last-k>=33:
            late=np.median(soft[k+20:k+32])
            if late>early*.003:later.append(float(np.clip(.087/max(.18,np.log(early/late)),.02,.36)))
    def median(v,a,b,default):return float(np.clip(np.median(v),a,b)) if v else default
    scatter=.5*float(np.ptp(np.percentile(strength,[15,85]))) if len(strength)>=4 else .18
    return Damping(median(ratio,.004,.116,.012),median(later,.027,.23,.088),
                    median(times,.012,.061,.025),min(.54,max(.058,scatter)),
                    median(contact,0.,2.,.5),len(times),median(tails,.00015,.052,.0),len(tails))

def balance(y,sr,notes,profile):
    """Undo uncontrolled sample-level changes from the pickup, cabinet and EQ.
    Follow planned accents rather than normalizing each hit to equal loudness.
    Gains move early into a transition and are flat over the pick attack.
    """
    if len(notes)<2:return y
    t=np.array([g.t for g in notes])
    dur=np.array([g.duration for g in notes])
    starts=np.rint(t*sr).astype(int)
    gap=np.diff(t,append=len(y)/sr)
    stop=starts+np.rint(np.minimum(.14,np.minimum(gap-.008,dur))*sr).astype(int)
    n=round(.005*sr)
    energy=np.mean(y[:len(y)//n*n].reshape(-1,n).astype('d')**2,1)
    rms=np.sqrt(ndimage.uniform_filter1d(energy,4,mode='nearest').clip(1.e-11))
    observed=[]
    for a,b in zip(starts,stop):
        piece=rms[max(0,round(a/n)):max(1,round(b/n))]
        observed.append(np.percentile(piece,65) if len(piece)>3 else 0.)
    played=np.asarray(observed)
    gain=np.asarray([g.gain for g in notes])
    # Recognition uses amp**0.70. Restore the player's true accent contrast.
    slope=1.27 if profile.drive<.25 else 1.04
    reduced=np.array([.84 if g.articulation in ('hammer','pull-off','slide','palm-mute') else 1. for g in notes])
    wanted=np.maximum(.07,gain)**slope*reduced
    error=20*np.log10(np.maximum(.00001,played)/wanted)
    reliable=played>max(np.max(played)*.036,.00005)
    if reliable.sum()<2:return y
    center=np.median(error[reliable])
    delta=np.where(reliable,np.clip(center-error,-5.9,5.6),0.)
    # Preserve a natural spread around any deliberate velocity; energy from
    # other still-ringing strings must not be ducked as if it were an error.
    limits=np.where(np.r_[False,(gap[:-1]<dur[:-1]+.015)],.63,.86)
    limits*=np.clip(gap/.142,.55,1.)
    delta*=limits*(1.-.45*profile.drive)
    x=[];db=[]
    for i,(start,v) in enumerate(zip(starts,delta)):
        if i:
            before=min(.043,.38*gap[i-1])
            x.append(start-round(before*sr));db.append(delta[i-1])
        x.append(start);db.append(v)
    env=np.interp(np.arange(len(y),dtype='f'),x,db).astype('f',copy=False)
    return y*np.exp(env*np.float32(.05*math.log(10.)))
