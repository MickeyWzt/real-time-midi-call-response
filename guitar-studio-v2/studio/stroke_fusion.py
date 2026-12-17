"""Reconcile two estimates of a single right-hand motion.

The onset head is trained against a Gaussian contact of sigma = 1.42 frames.
Thus the area under a split peak carries evidence for how many strokes it
represents, even when both peaks cross the onset threshold. Do not fret-hop
because one metallic attack dominated the first 10 ms in a phone recording.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks

AREA=np.sqrt(2.*np.pi)*1.42

def centers(z,old):
    ids=find_peaks(np.pad(z[:,0],(1,1)),height=.22,distance=6)[0]-1
    wide=(z[ids,28]>.50)&(z[ids,1]>.78)
    if len(ids)<2 or not wide.any():return ids
    t=np.array([a.t*100 for a in old])
    stack=[]
    for j,k in enumerate(ids):
        if stack and wide[j] and wide[stack[-1]]:
            i=stack[-1];a=ids[i]
            if k-a<=11:
                units=z[max(0,a-4):k+5,0].sum()/AREA
                reversal=abs(z[a,2]-z[k,2])>.55
                # Two well resolved broadband attacks and a sharp intervening
                # valley also protect fast sweeps in the SAME direction.
                both=np.sum((t>=a-3.8)&(t<=k+3.8))>=2
                depth=z[a:k,0].min()/min(z[a,0],z[k,0])
                if units<1.32 and not (reversal or (both and depth<.33)):
                    if z[k,0]>z[a,0]:stack[-1]=j
                    continue
        stack.append(j)
    return ids[stack]

def shared_attack(k,old,z):
    # At low signal levels the same motion can have several plausible
    # centres. A bounded local centroid is less sensitive than argmax.
    l,r=max(0,k-6),min(len(z),k+7)
    probs=z[l:r,0]
    align=1.-.78*abs(z[l:r,2]-z[k,2])
    w=probs*align
    shift=float(w@np.arange(l-k,r-k)/max(.0001,w.sum()))
    center=float(k+.81*shift)*.01
    if old is None:return center
    # The first treble or bass contact may precede the centre of a brush.
    # A late estimate often lands on the last string, so do not drag the
    # event to the right of the network's estimate.
    lag=center-old.t
    if lag<=.008:return center
    strength=np.clip((lag-.008)/.052,.0,1.)
    w=.12+.52*strength
    if len(old.notes)<3:w*=.38
    return float(center-lag*w)


def consistent(z,k,g,keep,i):
    # Sample a short window of onset logits through the *whole* rake, then
    # combine the held chord with the independently inferred string set.
    # Limit its reach to protect the following chord at fast tempi.
    a=round(g.t*100) if g else k
    low=max(0,min(a,k)-1)
    high=min(len(z),max(a,k)+3)
    if i>0:low=max(low,min(k,(keep[i-1][1]+k)//2+1))
    if i+1<len(keep):high=min(high,max(k+1,(keep[i+1][1]+k)//2+1))
    c=z[low:high]
    w=np.sqrt(c[:,0]+.12)
    w/=w.sum()
    mean=np.dot(w,c)
    discrepancy=max(0,k-a)
    b=float(np.clip(.32+.068*discrepancy,.32,.84))
    peak=z[k]
    onset=b*mean+(1.-b)*peak
    stop=min(len(z),k+9,keep[i+1][1] if i+1<len(keep) else len(z))
    held=z[max(0,low+1):stop,16:28]
    pc=.76*onset[3:15]+.24*(held.mean(0) if len(held) else peak[16:28])
    if g and len(g.notes)>=3:
        mask=np.zeros(12,'f')
        mask[[n%12 for n in g.notes]]=1.
        weight=float(np.clip(.095+.038*discrepancy,.095,.37))
        if len(g.notes)>=3 and 0<i<len(keep)-1:
            # Hysteresis applies only when the independent hand reading
            # agrees with its two neighbours. Never impose a chord vocabulary.
            prev,nxt=keep[i-1][2],keep[i+1][2]
            if prev and nxt and prev.strings==g.strings==nxt.strings:
                weight+=.15
        pc=(1-weight)*pc+weight*mask
    return pc,float(onset[2])

def separate(g,z):
    """An orphaned frame-level chord can be the sound of releasing a grip.
    Retain a weak attack if a new excitation is independently detectable.
    """
    if len(g.notes)<3 or g.gain>=.65 or g.pitch_paths:return True
    k=round(100*g.t)
    neighborhood=z[max(0,k-5):k+7,0]
    return bool(len(neighborhood) and np.max(neighborhood)>.115)
