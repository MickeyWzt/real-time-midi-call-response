"""Model the small vibration excited by a finger leaving a string.

This operates *after* the main pickup colour. The oscillator phases come
from the synthesized instrument and the hand impulse. Missing energy in
the frequency strips is budgeted against the sound already there. Never
bring up a gap which contains an intentional, quiet muted return stroke.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import signal
from . import lift
from .features import change_rate
from .instrument import SR

def target(pred,style,rng):
    center=pred[:,1]
    x=np.asarray(style.curve,'f').reshape(-1,lift.BANDS+1)
    # Limit the influence of a strongly pitched sound or a single
    # mislocated note-off. Learn the player's usual tilt in the early tail.
    trust=np.clip((np.exp(x[:,10:])-1.)*.12+.18,.0,.62)*(x[:,10:]>0.)
    trust*=np.array([.81,1.,.79,.45,.32,.20])[:,None]
    z=center+trust*np.clip(x[:,:10]-center,-15.,15.)
    # Give each hand movement a coherent force, not bin-wise white jitter.
    weight=np.clip(rng.normal(.08,.18,(len(z),1,1)),-.21,.39)
    z+=weight*(pred[:,2]-pred[:,0])*.54
    # Later estimates can include another unpitched stroke. The resonance
    # of this one release cannot acquire a second attack by itself.
    cut=np.array([-31.,-33.,-35.,-40.,-46.,-53.])[:,None]
    z=np.minimum(z,cut+np.array([2.,3.,2.,1.,0.,0.,-1.,-1.,-6.,-11.]))
    loss=np.array([0.,.59,1.78,4.08,8.,12.])[:,None]
    return np.minimum.accumulate(z+loss,axis=1)-loss

@lru_cache(1)
def bands():
    response=[]
    for lo,hi in ((69.,250.),(253.,787.),(780.,2100.),(2100.,4870.)):
        c=signal.butter(2,(lo,hi),'bandpass',fs=lift.RATE,output='sos')
        impulse=signal.sosfilt(c,np.r_[1.,np.zeros(4095)])
        c[0,:3]/=np.linalg.norm(impulse)
        response.append(c)
    return response

def excite(gesture,tail,part,pr,rng,n):
    s=lift.RATE
    t=np.arange(n,dtype='f')/s
    # How much of the original vibration was already transferred through
    # the bridge? Use only synthesized samples from before this release.
    modes=lift.FREQ*2.**((pr.cents+rng.normal(.0,2.8,6))/1200.)
    old=np.arange(-len(tail),0)/s
    bridge=np.sum((np.exp(2j*np.pi*modes[:,None]*old)*tail[None,:])*
                  np.linspace(.0,1.,len(old))[None,:],axis=1)
    rand=rng.uniform(.0,6.283185,6)
    offset=-np.angle(bridge/np.maximum(1.e-7,np.linalg.norm(bridge))+.56*np.exp(1j*rand))
    # A release excites the two transverse polarisations of a string.
    # Include the quiet second partial and small pitch relaxation.
    phase=2.*np.pi*modes[:,None]*(t+.00019*(1.-np.exp(-t/.037)))[None,:]
    phase+=offset[:,None]
    drift=rng.normal(.0,1.21,(6,1))
    rattle=np.sin(phase)+.206*np.sin(phase+drift*t[None,:]*6.283185+rand[:,None])
    rattle+=.26*np.sin(phase*2.+rand[:,None])*np.exp(-t[None,:]*16.)
    sound=np.zeros(n,dtype='f')
    for i in range(6):
        envelope=np.interp(t,lift.TIME,part[:,i])
        sound+=rattle[i]*envelope*np.float32(1.35)
    # Contact with the wound lower strings is more impulsive than
    # resonance. An independent band-limited brush dies first.
    hand=rng.standard_normal(n,dtype=np.float32)
    hand[rng.random(n)<.016]*=3.1
    hand*=np.clip(.76+.21*np.cos(t*rng.uniform(65.,200.)+rand[0])+.32*np.exp(-t/.028),.22,1.4)
    for i,c in enumerate(bands()):
        envelope=np.interp(t,lift.TIME,part[:,i+6])
        scatter=signal.sosfilt(c,hand)
        sound+=scatter*envelope*np.exp(-t*(1.+i*3.9))*(.77 if i<2 else .60)
    # After a chord, different fingers come off several milliseconds apart.
    handtime=.010 if gesture.multi else .006
    sound*=np.sin(np.minimum(1.,t/handtime)*1.570796)**2
    sound*=np.sin(np.minimum(1.,t[::-1]/min(.078,n/s*.43))*1.570796)**2
    return sound

def render(y,score,profile,seed):
    stamp=getattr(profile,'after',None)
    if not stamp or not stamp.observations or profile.drive>.4:return y,0
    if profile.selection not in ('auto','locked',profile.family):return y,0
    items=score.gestures
    ids,a,b,d=lift.positions(items,len(y)/SR,.081)
    if not len(ids):return y,0
    rng=np.random.default_rng([int(seed),672811])
    low=lift.analysis(y,SR)
    ref,db,ok=lift.extract(low,items,ids,a,b,d)
    x=lift.combine(lift.condition(items,ids,profile.family),stamp)
    expected=target(lift.infer(x,lift.weights()),stamp,rng)
    # Cap RMS relative to that particular attack. Don't imprint / amplify
    # noise that was present in a soft input recording.
    extra=np.maximum(0.,10.**(.1*expected)-10.**(.1*db))
    power=extra.sum(-1)**.5
    budget=np.array([.054,.044,.032,.021,.012,.006],dtype='f')
    extra=np.sqrt(extra)*np.minimum(1.,budget/(power+1.e-7))[:,:,None]
    extra*=ok[:,:,None]*np.array([1.,.97,.91,.91,.84,.82,.87,.86,.81,.68])
    sound=np.zeros(len(low),'f')
    count=0
    touched={k.after:float(k.at) for k in score.ghosts}
    for i,j in enumerate(ids):
        if not ok[i,0] or np.max(extra[i])<.0005:continue
        begin=int(round(b[i]*lift.RATE))
        left=min(.503,d[i]-.013,touched.get(j,b[i]+1.)-b[i]+.027)
        n=min(round(left*lift.RATE),len(low)-begin)
        if n<480:continue
        last=low[max(0,begin-1074):begin]
        vibration=excite(items[j],last,extra[i],profile,rng,n)
        sound[begin:begin+n]+=vibration*float(ref[i]/(1.+profile.drive))
        count+=1
    return (y+change_rate(sound,lift.RATE,SR)[:len(y)] if count else y),count
