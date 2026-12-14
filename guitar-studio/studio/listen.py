"""From recorded sound to grouped gestures. This module never uses a MIDI port."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import numpy as np
from scipy import fft, ndimage, signal

from .detect import ear, LOOKAHEAD_MS
from .events import Touch
from .features import SR, HOP, change_rate, mono
from .pitch import identify, contours, Reading, midi, _two
from .texture import counter
from .hand import hand, decode, representation
from .brush import brush, Brush
from .pitch import masks
from .strings import pick_string, shapes


@dataclass(frozen=True)
class Attack:
    frame: int
    offset: int   # 12 kHz sample
    prob: np.ndarray
    level: float
    rise: float

    @property
    def t(self):
        return self.offset / SR

    @property
    def ready(self):
        return self.frame*.01 + LOOKAHEAD_MS/1000 + .010


def rms(a):
    return float(np.sqrt(np.mean(a*a))) if len(a) else 0.


def locate(x, frame, prob):
    """Retain the actual pick transient even if the neural peak is a little late."""
    pos = frame*HOP
    lo = max(0,pos-6*HOP)
    segment = x[lo:pos+7*HOP]
    step = 30
    n = len(segment)//step
    if n<2:
        return None
    frames = segment[:n*step].reshape(n,step)
    power = np.sqrt(np.mean(frames**2,1)+1.e-13)
    power = ndimage.uniform_filter1d(power,3,mode='nearest')
    i = (pos-lo)//step
    level = float(power[i:].max(initial=0.))
    floor = float(np.min(power[:max(1,i)],initial=level))
    target = floor + max(.046*level, .04*(level-floor))
    possible = np.flatnonzero(power[:i+7]<=target)
    t = pos
    if len(possible) and floor<.66*level:
        k = int(possible[-1])
        if k > i+1 or k < i-15:
            # A nearby trough is only an anchor when followed by a real rise.
            k = int(possible[np.abs(possible-i).argmin()])
        t = lo+step*k
    if floor>=.55*level:
        t = max(0, pos-96)
    off = max(0,min(pos+120,t))
    return Attack(frame,off,prob,level,level/max(floor,1.e-7))


def scan(x, prob, gate_db=-58., threshold=.43):
    """One future feature frame for peak picking. No suppression by a later attack."""
    minimum = 10.**(gate_db/20)
    out = []
    energy = np.r_[0.,prob[:,0],0.]
    threshold_by_frame = np.full(len(prob),threshold)
    # The pick of the first note can already precede the recording.
    threshold_by_frame[:7] *= .86
    candidates = np.flatnonzero((energy[1:-1]>=threshold_by_frame) &
                                (energy[1:-1]>energy[:-2]) & (energy[1:-1]>=energy[2:]))
    for i in candidates:
        i = int(i)
        pick = locate(x,i,prob[i])
        if not pick or pick.level < minimum or len(x)-pick.offset < int(.032*SR):
            continue
        if out:
            last = out[-1]
            d = (i-last.frame)*.01
            if d<.066 or pick.t-last.t<.052:
                continue
            if last.prob[1]>.65 and pick.prob[1]<.42 and d<.108 and pick.prob[0]<.62:
                continue
            if d<.31 and last.prob[1]<.45 and pick.prob[1]<.38:
                # Slides and bends alter harmonic peaks without a new pick.
                if pick.rise<1.67 and pick.prob[0]<.79:
                    continue
            if d<.24 and last.prob[1]>.72 and pick.prob[1]<.27 and pick.rise<1.45 and pick.prob[0]<.78:
                continue
        out.append(pick)
    return out


def periodic_note(x):
    """First stable period in the pluck, robust to a moving end pitch."""
    if len(x)<388:
        return None,0.
    a = x-x.mean()
    corr = fft.irfft(abs(fft.rfft(a,n=2048))**2,n=2048)[:156]
    c = np.r_[0.,np.cumsum(a*a)]
    energy = c[len(a)-np.arange(len(corr))] + c[-1]-c[:len(corr)]
    score = 2*corr/np.maximum(1.e-13,energy)
    ids = np.flatnonzero((score[1:-1]>score[:-2]) & (score[1:-1]>=score[2:]))+1
    ids = ids[(ids>=9)&(ids<=151)]
    if not len(ids):
        return None,0.
    peak = score[ids].max()
    if peak<=0.:
        return None,0.
    idx = int(ids[score[ids]>=peak*.90][0])
    a,b,c = score[idx-1:idx+2]
    period = idx+.5*(c-a)/max(1.e-10,2*b-a-c)
    return float(midi(SR/period)),float(peak)


def voicing(x, a, end, previous=None):
    """Refine a stroke when its sustain is available; start from early candidates."""
    pos = a.offset
    first = a.frame*HOP
    short = x[max(pos,first-120):min(end,first+1140)]
    prob = a.prob
    pair = None
    probable = None
    if len(short)>=625:
        sketch = counter().observe(x[max(pos+110,first):min(end,first+1180)])
        counts, active = sketch
        strongest = int(active.argmax())+40
        if counts[0]>.53 and active.max()>.77 and (prob[3+strongest%12]>.48 or
              (counts[0]>.87 and prob[3+strongest%12]>.23 and prob[1]<.26)):
            probable=strongest
        candidates = np.argsort(-active)[:2]
        if end-first>round(.30*SR) and counts[1]>.08:
            # Short and medium windows disagree near a bend. Average their
            # evidence before treating a suspected second voice as a harmonic.
            other,notes=counter().observe(x[first+240:first+1510])
            merged=.55*active+.45*notes
            two=np.argsort(-merged)[:2]
            distance=abs(int(two[0])-int(two[1]))
            outside=np.partition(merged,-3)[-3]
            if (distance>=2 and merged[two].min()>.87 and outside<.62 and
                    (max(counts[1],other[1])>.26 or (distance%12!=0 and max(counts[1],other[1])>.17
                        and all(prob[3+(int(k)+40)%12]>.27 for k in two)))):
                pair=_two(tuple(40+int(i) for i in two),previous)
        if pair is None and (counts[1]>.54 and min(active[candidates])>.68 and abs(int(candidates[0])-int(candidates[1]))>=2
                and (prob[1]<.80 or np.partition(active, -3)[-3]<.61)
                and
                (prob[1]<.81 or counts[1]>.85 or np.sort(prob[3:])[-3]<.47)):
            pair = _two(tuple(40+int(i) for i in candidates),previous)
        if pair:
            return Reading(pair,support=float(counts[1]))
    if prob[1]<.47:
        early = x[pos+55:min(pos+675,end)]
        tone, strength = periodic_note(early)
        if tone is not None and strength>.74 and 39.55<tone<88.49:
            note = round(tone)
            if probable is not None and abs(note-probable)>=3:
                note=probable
            return Reading(((pick_string(note,previous),note),), support=strength, monophonic=strength)
    sample = short
    if prob[1]>=.34:
        lo = first+min(415,max(45,(end-first)//6))
        hi = min(end,first+2730)
        if hi-lo>=780:
            sample = x[lo:hi]
    texture = counter().observe(sample)
    r = identify(sample,prob,previous,texture)
    if r is None and sample is not short:
        r = identify(short,prob,previous)
    if r is None:
        return None
    if prob[1]<.19 and len(r.strings)>1 and r.monophonic<.65:
        tone, strength = periodic_note(x[pos+60:min(end,pos+805)])
        if tone is not None and strength>.51 and 39.55<tone<88.49:
            note = round(tone)
            r = Reading(((pick_string(note,previous),note),), support=strength, monophonic=strength)
    return r




def unpitched(segment):
    """Reject held broadband noise; normalize local bands to tolerate colored noise."""
    if len(segment)<680:
        return False
    values=[]
    for start in (110,500,890):
        y=segment[start:start+1060]
        if len(y)<565:
            break
        power=abs(fft.rfft(y*np.hanning(len(y))))**2
        mid=power[max(1,int(.006*len(y))):int(.37*len(y))]
        blocks=mid[:len(mid)//12*12].reshape(-1,12)
        normal=blocks/np.maximum(blocks.mean(1,keepdims=True),1.e-12)
        values.append(float(np.exp(np.log(normal+1.e-9).mean())))
    # Guitar pick noise decays into harmonic resonance in at least one frame.
    return bool(values and min(values)>.51 and np.mean(values)>.55)


def pedal_repeats(x, attacks):
    """Ignore correlated repeats and stationary gain changes in a ringing string.

    Only the decisions are deduplicated. The recorded tail, including effects,
    remains in the take passed to the player.
    """
    kept=[]
    for a in attacks:
        if unpitched(x[a.offset:a.offset+1960]):
            continue
        if kept and a.t-kept[-1].t>1.08 and kept[-1].prob[1]<.42:
            # A fading, bent or vibrating string can briefly form a second
            # spectral peak without being plucked again. Check actual power.
            k=a.offset
            delta=a.level/max(1.e-7,kept[-1].level)
            before=rms(x[max(0,k-1250):max(0,k-96)])
            after=rms(x[k:k+1200])
            if delta<.23 and a.prob[0]<.85 and a.prob[1]<.73:
                if (after<1.22*before and a.rise<1.9) or (delta<.057 and a.prob[0]<.76 and after<3.*before):
                    continue
        duplicate=False
        if kept and a.prob[1]<.46:
            for prev in kept[-3:][::-1]:
                dt=a.frame-prev.frame
                if dt<14 or dt>370 or prev.prob[1]>.53:
                    continue
                q,p=a.prob[3:],prev.prob[3:]
                similarity = float((p@q)/max(1.e-7,np.linalg.norm(p)*np.linalg.norm(q)))
                if similarity<.74:
                    continue
                at=a.frame*HOP
                if a.rise<1.18 and prev is kept[-1]:
                    before=x[max(0,at-1100):at-80]
                    after=x[at+40:at+1060]
                    if min(len(before),len(after))>600:
                        h1,z1=periodic_note(before)
                        h2,z2=periodic_note(after)
                        if h1 is not None and h2 is not None and abs(h1-h2)<.4 and min(z1,z2)>.63:
                            duplicate=True
                            break
                if a.level>.74*prev.level or a.rise>4.:
                    continue
                start=max(0,prev.frame*HOP-360)
                u=np.diff(x[start:start+1510],n=2)
                v=np.diff(x[max(0,at-1050):at+2380],n=2)
                if len(u)<830 or len(v)<len(u):
                    continue
                corr=signal.correlate(v,u,mode='valid',method='fft')
                acc=np.r_[0.,np.cumsum(v*v,dtype=np.float64)]
                norm=np.sqrt(np.maximum(1e-13,(acc[len(u):]-acc[:-len(u)])*(u@u)))
                if np.max(corr/norm)>.53:
                    duplicate=True
                    break
        if not duplicate:
            kept.append(a)
    return kept


def rolled_strokes(x, attacks):
    """Resolve an isolated slow brush after the strings have had time to ring.

    A soft second pick can be the same hand crossing another string. Merge
    only with positive evidence of a stable, compatible final grip. Multiple
    strong attacks or a mute between attacks remain separate events.
    """
    events = []
    resolved = {}
    i = 0
    while i<len(attacks):
        a=attacks[i]
        events.append(a)
        i+=1
        if len(x)-a.offset<int(.51*SR) or (a.rise<3.35 and a.frame>7):
            continue
        first=a.frame*HOP
        j=i
        while j<len(attacks) and attacks[j].t-a.t<=.313:
            b=attacks[j]
            # Closely staggered notes with no intervening mute can belong to
            # the same slow roll. Preserve two strong, separate sweeps.
            weak_bridge=(b.t-a.t<.20 and b.rise<3.25 and a.rise>8. and
                         (a.prob[1]<.75 or b.prob[1]<.64))
            if not weak_bridge:
                if b.rise>6.5 or (b.prob[1]>.79 and b.prob[0]>.64) or (a.prob[1]>.88 and b.prob[1]>.72 and b.prob[0]>.59):
                    break
                if b.prob[0]>.82 and a.prob[1]>.42 and b.prob[1]>.63:
                    break
            j+=1
        hold = attacks[j].offset if j<len(attacks) else len(x)
        if hold-first<round(.51*SR):
            continue
        if j>i and hold-first<round(.65*SR):
            continue
        if i>1 and a.t-attacks[i-2].t<.235 and j>i:
            continue
        if rms(x[first+2100:first+3410])<a.level*.085:
            continue
        early_size,early_notes = counter().observe(x[first+160:first+1320])
        if early_size[3]>.70 and (hold-first<.93*SR or a.rise<7.):
            continue
        if j==i and early_size[2]>.66 and np.partition(early_notes,-3)[-3]>.80:
            # All three strings may already be ringing. Require independent
            # support from the early harmonics before preferring those pitches.
            initial=identify(x[first+160:first+1320],a.prob,None,(early_size,early_notes))
            pitches={40+int(k) for k in np.argsort(-early_notes)[:3]}
            if initial and pitches=={n for _,n in initial.strings}:
                # Confirm the initial grip in a second, partly overlapping
                # window. Finger noise in the first 50 ms can add a false bass.
                other,active=counter().observe(x[first+410:first+1510])
                verified={40+int(k) for k in np.argsort(-active)[:3]}
                if other[2]>.48 and verified==pitches:
                    resolved[a.frame]=initial
                    continue
        views=[]
        for lo,hi in ((.165,.355),(.235,.431)):
            y=x[first+int(lo*SR):min(hold,first+int(hi*SR))]
            if len(y)<1540:
                continue
            size,active=counter().observe(y)
            if size[2]<.10 and (size[1]>.65 or a.prob[1]<.50 or size[0]>.6):
                continue
            p=a.prob.copy()
            p[1]=1.
            # Near the end of a roll the earliest partials of the attack
            # are no longer authoritative. Infer all pitches from sustain.
            p[3:]=0.
            v=identify(y,p,None,(size,active))
            if v and len(v.strings)==3:
                weight=float(size[2]+np.mean([active[n-40] for s,n in v.strings]))
                views.append((weight,v))
        if not views:
            continue
        value,grip=max(views,key=lambda row:row[0])
        agreement = len(views)==2 and views[0][1].strings==views[1][1].strings
        if value<(.52 if agreement else .88):
            continue
        if early_size[3]>.70 and (not agreement or value<1.45):
            continue
        if j>i:
            # The first sounding strings must be part of the sustained grip.
            early=early_notes
            if early.max()>.88 and max(early[n-40] for s,n in grip.strings)<.13 and value<1.66:
                continue
        elif early_size[1]>.30 and early_size[2]<.32 and np.partition(early_notes,-3)[-3]<.36:
            # A moving double stop can appear briefly triadic during a slide.
            original={40+int(q) for q in np.argsort(-early_notes)[:2] if early_notes[q]>.62}
            if not original.issubset({n for s,n in grip.strings}):
                continue
        resolved[a.frame]=grip
        i=j
    return events,resolved



def _basic(rough, proposal, pred, attack, span):
    """Balance the finite grip library with an unconstrained per-string reading."""
    if not proposal:
        return rough
    strings,root,q,weak=proposal
    p,frets,count=pred
    notes=tuple(n for _,n in strings)
    answer=Reading(strings,root,q,weak)
    if not rough:
        return answer if weak>.66 else None
    base=tuple(n for _,n in rough.strings)
    if base==notes:
        return Reading(strings,rough.root,rough.quality,rough.support,rough.monophonic)
    if len(base)==1 and len(notes)==1:
        # Early periodicity is more reliable for the start of an immediate slide.
        if abs(notes[0]-base[0])<=2 and rough.monophonic>.75:
            return rough
        return answer if weak>.76 else rough
    if len(base)==2 and span>.36 and p[base[0]-40]>.44 and p[base[1]-40]>.45:
        return rough
    if len(base)>=3:
        overlap={n%12 for n in base}=={n%12 for n in notes}
        if overlap and len(notes)>=3 and weak>.6:
            return answer
        ideal=all(attack.prob[3+n%12]>.70 for n in base)
        if ideal and attack.prob[1]>.95 and (len(notes)<3 or weak<.74 or len(notes)>len(base)):
            return rough
        if len(notes)==1 and attack.prob[1]>.69 and count[0]<.83:
            return rough
    if len(notes)==1 and len(base)==2 and attack.prob[1]>.7 and count[0]<.80:
        return rough
    if len(base)==1 and len(notes)>1 and rough.monophonic>.85 and attack.prob[1]<.17 and weak<.82:
        return rough
    if len(notes)>2 and root<0 and len(base)>=3 and rough.root>=0:
        if len(notes)==len(base) and weak<.85:
            return rough
    return answer if weak>.40 else rough


def combine(rough, pred, sweep, attack, prev, span, rolled=False):
    """Check chord evidence across octaves without losing independently struck notes.

    A two-string pluck is not enough to postulate a full chord. When the
    broad-stroke head and the pitches agree, choose the observed voicing if
    possible. Avoid forcing every chord into a major/minor template.
    """
    proposal = decode(pred,prev)
    choice = _basic(rough,proposal,pred,attack,span)
    p, frets, count = pred
    direct = Reading(*proposal) if proposal else None
    if rolled:
        # During a slow sweep the initial pitches may only be a subset.
        if direct and direct.support>.75 and len(direct.strings)>len(rough.strings) and (
                {n%12 for _,n in rough.strings}=={n%12 for _,n in direct.strings}):
            return direct
        return rough
    broad = sweep.broad
    if broad<.58:
        if (direct and direct.support>.61 and len(direct.strings)<3 and broad<.21
                and choice and len(choice.strings)>=3):
            return direct
        return choice
    if not choice or (len(choice.strings)<3 and broad<.85):
        return choice
    prob = sweep.pitch
    active = frozenset(np.flatnonzero(prob>=.5))
    if not 3<=len(active)<=6:
        return choice
    def agrees(read):
        return read and {n%12 for _,n in read.strings}==active
    if agrees(direct):
        if (agrees(rough) and len(rough.strings)==len(direct.strings)+1 and
                all(p[n-40]>.63 for _,n in rough.strings)):
            return rough
        return direct
    if agrees(rough):
        return rough
    if agrees(choice):
        return choice
    confidence = min(prob[list(active)])
    if broad<.82 or confidence<.64 or attack.prob[1]<.38:
        return choice
    if len(choice.strings)==2 and span>.35 and (broad<.97 or confidence<.85):
        return choice
    # For an incomplete brush estimate harmony separately from the held strings.
    # Only choose a known voicing with direct evidence from this attack.
    library, mask, chroma, sizes, nclass, bass = masks()
    same = (nclass==len(active)) & (chroma[:,list(active)].sum(1)==len(active))
    ids = np.flatnonzero(same)
    if not len(ids):
        return choice
    coverage=mask[ids]@p
    votes=(mask[ids]@(p-.36))-.11*np.maximum(0.,sizes[ids]-4.)
    best=int(np.argmax(votes))
    grip=library[ids[best]]
    if coverage[best]<1.28 and broad<.98:
        return choice
    return Reading(grip.strings,grip.root,grip.quality,float(confidence))


def vibrates(t,d):
    """Look for repeated oscillation, as opposed to one pitch drift or release."""
    if len(d)<35 or np.ptp(d)<.085:
        return False
    # Short overlapping windows also retain a vibrato played only on the tail.
    k=min(96,len(d))
    windows=np.lib.stride_tricks.sliding_window_view(d,k)[::19]
    axis=np.linspace(-1.,1.,k)
    y=windows-windows.mean(1,keepdims=True)
    y-=(y@axis/(axis@axis))[:,None]*axis
    freq=fft.rfftfreq(256,float(np.median(np.diff(t))))
    power=abs(fft.rfft(y*np.hanning(k),256,axis=1))**2
    band=(freq>=max(1.6,1.5/(k*.015)))&(freq<=10.5)
    peak=freq[np.argmax(power*band,1)]
    narrow=abs(freq[None,:]-peak[:,None])<=max(1.15,1.32/(k*.015))
    strength=np.sqrt(2.*(power*band).sum(1)/(.375*k*256))
    fraction=(power*narrow).sum(1)/np.maximum(1.e-12,power.sum(1))
    swing=np.ptp(np.percentile(y,[6,94],axis=1),axis=0)
    return bool(np.any((fraction>.68)&(strength>.026)&(swing>.105)))


def motion(paths, width):
    if not paths:
        return 'strum' if width>1 else 'pick'
    kinds = []
    for s, seq in paths:
        if len(seq)<6:
            continue
        t,d = np.asarray(seq).T
        d = ndimage.median_filter(d,5,mode='nearest')
        start = np.median(d[:3])
        span = np.percentile(abs(d-start),92)
        if span>.70:
            passed = t[np.where(abs(d-start)>.77*span)[0][0]]
            settled=d[(t>=passed+.04)&(t<=passed+.52)]
            # A quick transition followed by a stable fretted pitch suggests a
            # slide. A smooth rise, overshoot or release suggests a bend.
            reach=abs(np.median(settled)-start) if len(settled) else 0.
            if (passed<min(.40,.155+span*.041) and reach>.75*span and
                    abs(reach-round(reach))<.29 and len(settled)>=4 and
                    np.percentile(abs(settled-np.median(settled)),72)<.21):
                kinds.append('slide-like')
            else:
                kinds.append('bend-like')
        elif vibrates(t,d) or (len(d)<35 and span>.22 and np.std(d)>.12):
            kinds.append('vibrato-like')
    if width>=3:
        # A changing resonance is not enough. Require movement over multiple
        # frames and a stable start on a sounding string.
        if any(k in ('bend-like','slide-like') for k in kinds):
            for _,seq in paths:
                curve=np.asarray(seq)[:,1]
                if len(curve)<15 or abs(float(np.median(curve[:4])))>.37:
                    continue
                filtered=ndimage.median_filter(curve,5,mode='nearest')
                if (np.max(abs(np.diff(filtered)),initial=0.)<.55 and
                        np.count_nonzero(abs(filtered-filtered[0])>.63)>=6):
                    return 'moving-chord'
        return 'strum'
    if width==2:
        return 'moving-pair' if kinds else 'double'
    return kinds[0] if kinds else 'pick'


def active_length(x):
    if len(x)<240:
        return len(x)/SR
    r = np.sqrt((x[:len(x)//120*120].reshape(-1,120)**2).mean(1))
    nz = np.flatnonzero(r>max(.00015,.052*r.max()))
    if not len(nz):
        return len(x)/SR
    return min(len(x)/SR, .01*(nz[-1]+2))


def analyze(audio, rate, *, gate_db=-58., fast=False, capture_paths=True, prior=None, threshold=.43, cache=None):
    x = change_rate(mono(audio),rate,SR)
    if len(x)<360 or np.max(np.abs(x))<10.**(gate_db/20):
        return []
    prob = ear().predict(x,SR) if prior is None else prior
    attacks = scan(x,prob,gate_db,threshold)
    attacks,rolls = (attacks,{}) if fast else rolled_strokes(x,pedal_repeats(x,attacks))
    events = []
    previous = None
    detailed = None
    if attacks and not fast:
        frames = [a.frame for a in attacks]
        features = representation(x) if cache is None else cache.grid(x,representation)
        detailed = hand().infer(x,frames,features)
        sweeps = brush().infer(features,frames)
    for k,a in enumerate(attacks):
        stop = attacks[k+1].offset if k+1<len(attacks) else len(x)
        if fast:
            stop = min(stop,a.frame*HOP+1200)
        read = rolls.get(a.frame)
        if not read:
            read = voicing(x,a,stop,previous) if cache is None else cache.voicing(x,a,stop,previous,voicing)
        if detailed is not None:
            read=combine(read,detailed[k],sweeps[k],a,previous,(stop-a.offset)/SR,a.frame in rolls)
        if not read:
            continue
        strings = read.strings
        segment = x[a.offset:stop]
        width = len(strings)
        if (a.prob[0]<.55 and a.prob[1]<.4 and width>1 and a.rise<1.45):
            continue
        if width==1:
            previous = strings[0]
        dur = float(active_length(segment))
        if dur<.035:
            continue
        paths = ()
        if not fast and capture_paths and (width<=2 or (dur>=.34 and width==3)):
            part=segment[:min(round(dur*SR),4*SR)]
            paths = contours(part,strings) if cache is None else cache.contours(part,a.offset,strings,contours)
        action = motion(paths,width)
        if action=='strum':
            paths=()
        p = float(a.prob[2])
        spread = min(.55*dur, .011*(width-1), .055) if width>1 else 0.
        if width>1 and detailed is not None:
            q = sweeps[k]
            p = .35*p+.65*q.up
            spread = min(.57*dur, .78*q.milliseconds/1000 + .22*spread, .095)
        up = p>=.5 if width>=3 else None
        amp = rms(segment[:1450])
        start = a.t if width==1 else max(a.t, a.frame/100-.008)
        events.append(Touch(t=start,duration=dur,strings=strings,gain=amp,up=up,spread=spread,capture=a.t,
                            root=read.root,quality=read.quality,articulation=action,pitch_paths=paths,
                            confidence=float(a.prob[0]),direction_confidence=max(p,1.-p) if width>=3 else 0.,
                            ready=a.ready))
    if not events:
        return []
    norm = max(float(np.median([g.gain for g in events])),1.e-5)
    return [replace(g,gain=float(np.clip((g.gain/norm)**.72,.36,1.86)),source=i) for i,g in enumerate(events)]
