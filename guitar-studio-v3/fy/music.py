"""Constrained decoding of role, timing and pitch probabilities. No chart or clock input."""
import numpy as np
from .hands import Hands
from .cpu import Motion
from .rhythm import Brush

PCS = np.arange(40,85)%12
FOLD = np.eye(12)[PCS]
NAMES = 'C Db D Eb E F Gb G Ab A Bb B'.split()
TRIADS = np.array([[r,(r+third)%12,(r+7)%12] for third in (4,3) for r in range(12)])
WEIGHTS = np.eye(12)[TRIADS].sum(1)
SCALES = np.array([np.roll([1,0,1,0,1,1,0,1,0,1,0,1],i) for i in range(12)])


class Decoder:
    def __init__(self,seed=7,brush=False):
        self.hands = Hands(seed)
        self.brush = Brush() if brush else None
        self.motion = Motion()
        self.space = .28
        self.prev_grip = []
        self.human = np.zeros(45)
        self.colour = np.zeros(12)
        self.bass = np.zeros(12)
        self.chord = None
        self.role = None
        self.belief = .5
        self.line = []
        self.last = -100.
        self.peak = -80.
        self.active = -10.
        self.touch = -10.
        self.first = None
        self.prev = (0.,0.)
        self.count = 0
        self.switch = -1.
        self.phrase = 0
        self.log = []

    def listen(self,now,hear,role,db,rise):
        self.peak = max(db,self.peak-.13)
        if db>max(-62.,self.peak-20.):
            self.active = now
            if self.first is None:
                self.first = now
            if rise>.17 or db>self.peak-5:
                self.touch = now
            self.belief = .69*self.belief+.31*role
            if self.belief>.74 or self.belief<.26:
                kind = 'lead' if self.belief>.74 else 'support'
                if self.role!=kind:
                    self.switch,self.role,self.count = now,kind,0
                    self.phrase = 0
                    self.space = .28
        # Keep chord memory through short gaps, lose it on prolonged silence.
        if now-self.active>1.5:
            self.first = None
            self.role = None
            self.belief = .5
            self.chord = None
            self.bass *= 0
            self.colour *= .7
            self.human *= 0
            self.line.clear()
        if self.role is None:
            return
        a = np.maximum(0,hear-.24)**1.4 if db>-62 else np.zeros(45)
        self.human = .83*self.human+.17*a
        short = self.human@FOLD
        self.colour = .991*self.colour+.009*short
        low = (a*np.linspace(1.,0.,45)**3)@FOLD
        self.bass = .88*self.bass+.12*low
        if short.max()<.037:
            return
        key_scores = SCALES@self.colour
        key = SCALES[key_scores.argmax()]
        root = self.bass/(self.bass.max()+1e-5)
        score = WEIGHTS@(short/(short.sum()+.01)) + .27*root[TRIADS[:,0]] + .074*(WEIGHTS@key)
        if self.chord is not None:
            score[self.chord] += .095 if self.role=='lead' else .28
        self.chord = int(score.argmax())

    def tune(self,pc,interval,hold):
        p = np.arange(57,77)
        last = self.line[-1] if self.line else 65
        motion,shape = self.motion.predict(self.human@FOLD,self.colour,self.line,interval)
        contour = motion[(p-last+12).clip(0,24)]
        harmonic = WEIGHTS[self.chord][p%12]
        key_score = (SCALES@self.colour)+.25*self.colour
        key = SCALES[key_score.argmax()]
        strong = self.phrase==0 or self.phrase>=4 or interval>.64
        strength = (.65 if strong else .22)*harmonic + .63*key[p%12]
        if strong:
            strength += .48*harmonic
        delta = abs(p-last)
        score = .52*np.log(.16+pc[p%12]) + strength + .51*contour
        score -= .051*abs(p-66) + .12*np.maximum(0,delta-5)
        score -= (delta>9)*2
        if self.count==0:
            score += harmonic*.85
        if self.line:
            score -= (delta==0)*1.72
            score -= (delta==1)*(1.-harmonic)*.45
            for i,q in enumerate(reversed(self.line[-6:])):
                score -= (p==q)*(.44 if i<3 else .19)
            if len(self.line)>2 and self.line[-3]==last:
                score -= (p==self.line[-2])*2.6
        score += self.hands.rng.gumbel(size=len(p))*.38
        pitch = int(p[score.argmax()])
        self.line.append(pitch)
        self.line = self.line[-12:]
        return [pitch],shape

    def support(self,pc,multi):
        root,third,fifth = TRIADS[self.chord]
        low = 40+(int(root)-40)%12
        anchor = low
        if self.count%3==1 and pc[fifth]>.65*pc[root]:
            anchor = 40+(int(fifth)-40)%12
        grip = [anchor]
        if multi>.31 or self.count%3==2:
            tones = sorted([low+7,low+int((third-root)%12)+12,low+12])
            upper = [p for p in tones if p>anchor+3 and p<64]
            if upper:
                grip.append(max(upper,key=lambda n:pc[n%12]-.006*(n-anchor)))
                if multi>.68 and len(upper)>1 and self.count%3!=1:
                    grip = sorted(set([anchor,upper[0],upper[-1]]))
        if grip==self.prev_grip:
            grip = [int(low+7)] if len(grip)>1 else [low,low+7]
        self.prev_grip = grip
        return grip

    def advance(self,now,out,role,heard,db,rise):
        self.listen(now,heard,role,db,rise)
        p, density, poly, duration, energy = out[:5]
        old,prev = self.prev
        self.prev = prev,float(p)
        if (self.first is None or self.role is None or self.chord is None
                or now-self.first<.70 or now-self.active>.27 or now-self.touch>.92):
            return []
        lead = self.role=='lead'
        if now-self.switch<(.09 if lead else .20):
            return []
        gap = now-self.last
        limit = (self.space if lead else .55) - .14*(density-.33)
        if gap<limit:
            return []
        # Listen for a peak in the model's predicted entrance distribution.
        # The previous prediction was for [now, now+80ms); commit only at +40ms.
        floor = (.285 if lead else .34) - .10*min(1.,gap) - .135*(density-.34)
        if self.count==0:
            floor -= .074
        # With a silent self channel the model can predict increasingly low
        # probabilities. Relax the decision only while the partner stays active.
        elif gap>1.45 and now-self.touch<.22 and now-self.active<.08:
            floor = max(.115 if lead else .155, floor-.085*(gap-1.45))
        if prev<floor or not (old<=prev and p<prev):
            return []
        if lead and self.phrase>=5 and gap<.64:
            return []
        if not lead and gap<.76 and (prev<.48 or self.count%3==0):
            return []
        return self.perform(now,out,gap,prev,db)

    def perform(self,now,out,gap,prev,db):
        """Use the same articulation, fingerings and synth controls in both trials."""
        lead = self.role=='lead'
        poly,duration,energy=out[2:5]
        at = now+.04
        vel = float(np.clip((.36+.45*energy)*(.95 if lead else .76)
                            *10**(min(0.,db-self.peak+7)/70),.22,.78))
        hold = float(np.clip(1.69*duration**2,.13,.75))
        hold *= 1.35 if lead else 1.65
        if gap>=.639:
            self.phrase=0
            hold *= 1.14
        pc = out[5:]
        if lead:
            pitches,(pace,sustain,force) = self.tune(pc,gap,hold)
            self.space = float(np.clip(.68*pace,.185,.45))
            hold = .56*hold+.6*float(sustain)
            if self.phrase>=4:
                hold = max(hold,.53)
            vel *= float(np.clip(.45+.74*force,.72,1.12))*(1.04 if self.phrase==0 else .91)
        else:
            pitches = self.support(pc,poly)
            hold = min(.89,hold*1.24)
            vel *= .89 if len(pitches)>1 else .94
        if not lead and self.brush:
            up = gap<.82 and self.count%2==1
            hold = min(.37 if up else .79,hold*1.36)
            notes = self.brush.sweep(self.hands,self.chord,at,hold,vel*(.72 if up else .88),up)
        else:
            notes = self.hands.play(at,pitches,vel,hold,lead)
        self.log.append(dict(at=round(at,4),heard_through=round(now,4),role=self.role,lead_prob=round(self.belief,3),
                             chord=NAMES[self.chord%12]+('m' if self.chord>=12 else ''),attack=round(prev,3),
                             notes=[dict(string=6-n.string,pitch=n.pitch,delay=round(n.time-at,4),hold=round(n.hold,3),
                                         velocity=round(n.velocity,3)) for n in notes]))
        self.last = now
        self.count += 1
        self.phrase += 1
        return notes
