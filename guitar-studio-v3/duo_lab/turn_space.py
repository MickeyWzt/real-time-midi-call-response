"""Does the joint texture tend to leave the next 280 ms open? No stem labels."""
from collections import deque
import json,hashlib
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
import soundfile as sf
from fy.ear import SR,BLOCK
from .turn_probe import HOME
from .reference_player import JointEvents

class Texture:
    def __init__(self):
        self.ear=JointEvents()
        self.peak=-70.
        self.db=deque([-75.]*25,maxlen=25)
        self.last=np.zeros(120,'f')
        self.hann=np.hanning(480).astype('f')
        self.motion=deque([0.]*25,maxlen=25)
        self.age=0.
        self.count=0

    def push(self,x,t):
        self.ear.listen(x,t)
        y=x.reshape(480,4).mean(1)
        level=10*np.log10(1.e-9+float(y@y)/480)
        self.peak=max(level,self.peak-.115)
        self.db.append(level)
        mag=np.abs(np.fft.rfft(y*self.hann,512))[3:123]
        shape=mag/(.01+float(mag.sum()))
        flux=float(np.maximum(0.,shape-self.last).sum())
        self.last=shape
        self.motion.append(flux)
        d=np.array(self.db)
        m=np.array(self.motion)
        events=self.ear.events
        times=[a for a,b,c in events if t-a<=2.]
        self.age=min(t-times[-1],1.) if times else 1.
        self.count=len(times)
        recent=np.diff(times[-5:])
        gaps=list(recent[::-1])+[.29]*4
        values=[self.age,self.age**2,self.count,level-self.peak,
                *gaps[:3],np.mean(gaps[:4]),abs(gaps[0]-gaps[1]),
                float(shape[:12].sum()),float(shape[12:32].sum())]
        for n in (2,4,8,16,25):
            values.extend((level-d[-n],level-d[-n:].max(),level-d[-n:].mean(),
                           m[-n:].max(),m[-n:].mean()))
        return np.asarray(values,dtype='f')

class Space:
    def __init__(self,path=HOME/'space.npz'):
        with np.load(path,allow_pickle=False) as z:self.w=dict(z)
        self.texture=Texture()
        self.prob=0.

    def push(self,x,t):
        w=self.w
        v=self.texture.push(x,t)
        scaled=np.clip((v-w['mean'])*w['scale'],-3.,3.)
        self.prob=float(expit(scaled@w['coef']+w['bias']))
        return self.prob
