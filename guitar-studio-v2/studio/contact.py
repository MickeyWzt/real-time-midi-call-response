"""Direction, pressure, legato joins and the hand returning to a vibrating string.

All exemplars are isolated excitations at actual string positions. Time
alignment is used on single vibrations, never on captured session audio.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import signal
from .strings import TUNING
from .instrument import bank,SR
from .imprint import harmonics,min_phase,PARTIALS

def alternate(shot,normal,key,profile,last,rng):
    """Give a new pick a different contact while retaining the tonal centre."""
    before,prevkey,prevpitch=last if last else ('',None,None)
    recent=prevpitch==shot.p
    if profile.family!='electric':
        from .surface import choose
        which=choose(shot,normal,key,profile,last,rng)
        if which:return which
        if recent and prevkey==key and rng.random()<.54:
            level=1 if key[2]!=1 else (0 if shot.gain<.66 else 2)
            alt=(shot.s,shot.p,level)
            if alt in normal.info:return normal,alt
        return normal,key
    if shot.technique in ('harmonic','pinch-harmonic'):return normal,key
    other=bank('touch')
    length=shot.hold/SR
    if shot.technique in ('hammer','pull-off') and last:
        f=shot.p-prevpitch
        technique=10+f if f>0 else 20-f
        k=(shot.s,shot.p,technique)
        if k in other.info:return other,k
    if shot.technique in ('slide','hammer','pull-off'):return normal,key
    if shot.technique in ('palm-mute','dead'):
        k=(shot.s,shot.p,2)
        if before=='touch' and prevkey==k:
            alternate=bank('touch_bridge')
            if k in alternate.info:return alternate,k
        if k in other.info and (before!='touch' or prevkey!=k):return other,k
        return normal,key
    # Weak staccato tends to the edge of the pick; strong, held downstrokes
    # have a deeper contact. Do not choose a different pickup at every note.
    candidate=[(normal,key,1.14)]
    bare=normal.info[key]['onset']<12
    for layer,weight in [(0,.52+.46*bare),(1,1.25 if profile.imprint.stop>.28 else .37),(4,.24)]:
        k=(shot.s,shot.p,layer)
        if k not in other.info:continue
        if layer==1 and (shot.motion or length>.36 or length<.078):continue
        if layer==4 and (shot.direction is not None or profile.brightness>.83):continue
        if layer==1 and length<.23:weight+=.33
        candidate.append((other,k,weight))
        if layer in (0,1) and (recent or profile.pickup>=3):
            bridge=bank('touch_bridge')
            if k in bridge.info:
                candidate.append((bridge,k,weight*(.36+.14*profile.pickup)))
    if len(candidate)==1:return normal,key
    weights=np.asarray([weight*(.025 if recent and lib.name==before and k==prevkey else 1.)
                        for lib,k,weight in candidate])
    i=int(rng.choice(len(candidate),p=weights/weights.sum()))
    return candidate[i][:2]

def same_pickup(shot, original, proposed, profile):
    """Keep the DI of a normal electric pluck on its measured pickup.

    Adjacent neck, bridge and humbucker takes have different combs and
    different decays, even after correction at the harmonic peaks. Keep
    recorded changes of articulation. Pressure, angle, pitch motion and
    damping are varied separately on the chosen physical excitation.
    """
    lib,key=proposed
    if (profile.family!='electric' or original[0].name!='electric'
            or lib.name not in ('touch','touch_bridge') or key[2] not in (0,1,4)
            or shot.technique in ('staccato','snap','palm-mute','dead','harmonic',
                                  'pinch-harmonic','hammer','pull-off','slide')):
        return proposed
    home,k=original
    if k[:2]!=(shot.s,shot.p) or home.info[k]['samples']<min(shot.hold,.22*SR):
        return proposed
    return original

def join(x,y,at,sr,frequency,overlap=.022):
    """Choose a phase-compatible overlap and a smooth exit to y.
    x has a variable hold, y has its anchor at sample 0 plus search radius.
    """
    width=min(round(sr*overlap),at,len(x)-at)
    radius=min(round(sr*.007),max(28,round(.61*sr/frequency)))
    radius=min(radius,(len(y)-width)//2-1)
    if width<24 or radius<2 or at<0:return x
    a=x[at:at+width]
    b=y[:width+2*radius]
    dot=signal.correlate(b,a,'valid',method='auto')
    power=np.r_[0.,np.cumsum(b*b,dtype='d')]
    rms=np.maximum(power[width:]-power[:-width],1.e-10)
    den=np.sqrt(rms*max(1.e-10,float(a@a)))
    align=dot/den
    j=int(np.argmax(align-.072*abs(np.arange(len(align))/radius-1.)))
    gain=np.clip(np.linalg.norm(a)/np.sqrt(rms[j]),.53,1.76)
    tail=y[j:]*float(gain)
    alpha=np.sin(np.linspace(0.,np.pi*.5,width,dtype='f'))**2
    # Highly correlated signals need a linear crossfade; uncorrelated
    # transitions need a little extra energy through the crossover.
    boost=1./np.sqrt(np.maximum(.47,1.-2.*alpha*(1.-alpha)*(1.-max(0.,align[j]))))
    tail[:width]=(a*(1.-alpha)+tail[:width]*alpha)*boost
    return np.concatenate([x[:at],tail]).astype('f',copy=False)

def vibration(shot,lib,key,raw):
    """Preserve the physical stop or the new finger contact at the chosen time."""
    if not lib.name.startswith('touch'):return raw
    layer=key[2]
    p=shot.p
    f=440.*2.**((p-69.)/12.)
    target=shot.hold
    r=lib.info[key].get('release',0)
    if layer>=10:
        # A real legato finger contact with a very short capture may have
        # to ring beyond the recorded note. Continue on the very same string.
        body=lib.read((shot.s,p,0))
        at=min(r-round(SR*.055),len(raw)-round(SR*.068),round(SR*.147))
        if at>=round(SR*.028) and target>=at:
            return join(raw,body[round(.088*SR):],at,SR,f,.034)
        return raw
    if layer not in (1,2):return raw
    if layer==2 or abs(target-r)<round(.016*SR):return raw
    start=target-round(.051*SR)
    window=r-round(.057*SR)
    if window<100 or start<round(SR*.018):return raw
    if target>r:
        # Begin the longer note with the natural excitation at this fret.
        raw2=lib.read((shot.s,p,0))
    else:raw2=raw
    return join(raw2,raw[window:],start,SR,f,.025)

@lru_cache(640)
def response(name,key,pickup):
    # Map an alternative excitation toward the active pickup without a hard
    # per-bin spectrum replacement. Retain the original attack and beating.
    target=bank('electric')
    base=target.read(target.closest(key[0],key[1],pickup))
    sig=bank(name).read(key)
    src=harmonics(sig[round(.024*SR):],key[1],SR)
    dst=harmonics(base[round(.024*SR):],key[1],SR)
    if src is None or dst is None:return np.ones(1,'f')
    change=np.clip(dst-src,-10.,8.)*.61
    f=440*2**((key[1]-69)/12)*PARTIALS
    use=f<7700.
    return min_phase(np.r_[0.,f[use],9200.],np.r_[0.,change[use],0.],SR,n=2048,support=670)

def standardize(y,lib,key,profile):
    if not lib.name.startswith('touch') or key[2] in (2,3) or len(y)<260:return y
    taps=response(lib.name,key,profile.pickup)
    z=signal.oaconvolve(y,taps)[:len(y)]
    n=min(len(y),int(SR*.139))
    z*=float(np.clip(np.linalg.norm(y[:n])/max(.01,np.linalg.norm(z[:n])),.47,2.1))
    return z.astype('f',copy=False)

def color(shot,y,profile,rng):
    """Independent physical fluctuations in pick angle, position and pressure."""
    if len(y)<160:return y
    period=SR/(440*2**((shot.p-69)/12))
    # Spectral comb of a pluck displaced along the string. The timbre of
    # an upstroke differs especially in the first milliseconds.
    blade=float(np.clip(rng.normal(.108+.023*(shot.direction is True),.039),.042,.245))
    lag=max(1,round(period*blade))
    depth=rng.uniform(.044,.155)
    if shot.technique in ('hammer','pull-off'):depth*=.4
    if len(y)>lag:y[lag:]-=depth*y[:-lag].copy()
    if shot.motion or shot.technique in ('hammer','pull-off'):return y
    n=min(len(y)-2,round(rng.uniform(.019,.076)*SR))
    # Shorter spectral attack at higher pick pressure.
    form=signal.lfilter([.19],[1.,-.81],y[:n])
    tilt=np.clip(rng.normal(.24*min(1.,shot.gain)-.14,.15),-.26,.36)
    y[:n]+=(y[:n]-form)*np.linspace(tilt,0.,n)
    return y

def friction(tracks,score,profile,rng):
    """Generate a quiet unpitched layer only at actual hand movements."""
    if profile.family!='electric':return 0
    lib=bank('contact')
    groups=[[k for k in lib.info if k[0]==v] for v in range(3)]
    actions=0
    def add(kind,t,where,strength,duration):
        nonlocal actions
        if not groups[kind] or t<=0 or strength<.0001:return
        key=groups[kind][rng.integers(len(groups[kind]))]
        raw=lib.read(key)
        at=max(0,round(t*SR))
        n=min(len(raw),round(duration*SR),tracks.shape[1]-at)
        if n<94:return
        noise=raw[:n].copy()
        attack=min(n//4,round(.003*SR))
        noise[:attack]*=np.linspace(0.,1.,attack)
        end=round(.59*n)
        noise[-end:]*=np.linspace(1.,0.,end)**1.2
        amp=max(.24,float(noise.std()))
        tracks[where,at:at+n]+=noise*(strength/amp)
        actions+=1
    voiced=score.gestures
    for j,g in enumerate(voiced):
        nxt=voiced[j+1] if j+1<len(voiced) else None
        w=g.strings[0][0]
        level=g.gain/(1.+1.91*profile.drive)
        span=(nxt.t-g.t) if nxt else g.duration+.26
        rest=span-g.duration
        stop=g.t+g.duration
        if g.duration<span*.82 and rest>.036:
            add(0,stop-.009,w,level*rng.uniform(.009,.029),min(.076,rest+.007))
        if nxt:
            s,p=g.strings[0];u,q=nxt.strings[0]
            slide=abs((q-TUNING[u])-(p-TUNING[s]))
            same=g.strings==nxt.strings
            if not same and ((slide>=2 and min(s,u)<4) or nxt.articulation=='slide'):
                size=min(.109,span*.27,rng.uniform(.045,.11))
                force=min(.055,.0049+.0041*slide)*level
                add(2,nxt.t-size-.008,s,force,size)
            if nxt.up is not None and (not same or g.up!=nxt.up or rng.random()<.4):
                add(1,nxt.t-rng.uniform(.009,.026),u,level*rng.uniform(.007,.023),.033)
        elif g.duration<.46 and profile.imprint.stop>.28:
            add(2,stop+.018,w,.011*level,.075)
    return actions
