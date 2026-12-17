"""How tone changes between plucks, and between a pluck and its sustain.

The reference is a set of unordered spectral statistics. Each answer has
its own vibrating strings, phases, timing, positions and dynamics.
"""
from functools import lru_cache
import numpy as np
from scipy import ndimage
from . import voiced as v, resound
from .instrument import ROOT, SR
from .features import mono

MODEL=ROOT/'models/colour_motion_1.npz'
PARTS=3


def floor_db(power):
    """Robust pressure *between* partials, relative to voiced energy."""
    total=power[:,2:476].sum(1).clip(1.e-10)
    levels=[]
    for lo,hi in ((76,154),(154,266),(266,388)):
        band=power[:,lo:hi]
        levels.append(v.db((hi-lo)*np.median(band,axis=1)/total))
    return np.column_stack(levels).clip(-82.,0.)


def residual_stamp(power,a,events):
    _,_,age,_,until=articulation(len(a),events)
    keep=(age>.070)&(age<.32)&(until>.025)&(a[:,0]>-22.)
    if keep.sum()<16:return ()
    f=floor_db(power[keep])
    return tuple(tuple(map(float,row)) for row in np.percentile(f,[15,50,85],axis=0))


def capture(x,notes):
    if len(notes)<3 or len(x)<v.RATE*.65:return ()
    start=max(0,len(x)-v.RATE*12)
    if np.max(np.abs(x[start:]),initial=0.)<1.e-7:return ()
    e=v.events(notes)
    e[:,0]-=start/v.RATE
    e=e[e[:,0]>=-.25]
    if len(e)<3:return ()
    p=v.power(v.waves(x[start:],v.N,v.H))
    return residual_stamp(p,v.descriptors(p),e)


def articulation(n,events):
    j,age,off,until,gap=v.timing(n,events)
    # Measure around the middle of the sweep, not just its bass string.
    elapsed=age-np.minimum(.024,events[j,7]*.32)
    start=np.exp(-.5*((elapsed-.023)/.030)**2)
    end=np.clip((off+.012)/.070,0.,1.)*(1.-start)
    weights=np.column_stack((start,1.-start-end,end))
    return j,weights,age,gap,until


def context(a,events):
    """Estimate expected colour at each contact from comparable playing.

    A high-string pickup should not be equalized towards a bass chord.
    The mixture keeps track of short/long, weak/strong and shifted grips.
    """
    j,mass,age,gap,until=articulation(len(a),events)
    active=np.clip((a[:,0]+35.)/23.,0.,1.)*(age>=-.006)
    mass=mass*active[:,None]
    # Profile each pluck and its ringing body separately. No previous
    # session, recording lookup, or generated waveform in the profile.
    k=len(events)
    pooled=np.zeros((k,PARTS,v.C),'f')
    count=np.zeros((k,PARTS),'f')
    np.add.at(pooled,j,mass[:,:,None]*a[:,None,:])
    np.add.at(count,j,mass)
    center=(active@a)/max(.001,active.sum())
    mean=(pooled.sum(0)+center*4.)/(count.sum(0)[:,None]+4.)
    colours=(pooled+mean*1.3)/(count[:,:,None]+1.3)
    index=np.arange(k)
    diff=events[:,None,[2,3,4,5]]-events[None,:,[2,3,4,5]]
    distance=np.sum((diff/np.array([6.,7.,1.6,.52],'f'))**2,axis=2)
    similarity=np.exp(-.5*distance-.13*abs(index[:,None]-index))
    np.fill_diagonal(similarity,0.)
    observed=similarity@(count/(count+2.))
    avg=(similarity@(pooled/(count[:,:,None]+2.)).reshape(k,-1)).reshape(k,PARTS,v.C)
    expected=(avg+mean*.48)/(observed[:,:,None]+.48)
    return colours,expected,mean


def design(a,events,style,family,drive):
    j,mass,age,gap,until=articulation(len(a),events)
    colours,expected,mean=context(a,events)
    step=np.arange(len(events))
    before=colours[np.maximum(0,step-1)]
    after=colours[np.minimum(len(events)-1,step+1)]
    snapshot=lambda x:np.einsum('jk,jkl->jl',mass,x[j])
    here=snapshot(colours)
    similar=snapshot(expected)
    played=events[j]
    held=np.maximum(.043,played[:,1])
    condition=mass@style[1:]
    neighbor=here-.5*snapshot(before+after)
    source=condition-mass@mean
    q=np.column_stack((mass,age.clip(-.03,.50),np.log(held),np.log(gap),
                       (until<.044),played[:,2:9],np.full(len(j),drive),
                       np.tile([family==k for k in ('steel','nylon','electric')],(len(j),1))))
    # Predict differences at the same contact age, not a globally flat EQ.
    return np.column_stack((a,here-similar,neighbor,a-here,source,
        colours[j,0]-colours[j,1],mass[:,0:1]*(here-similar),
        (a[:,0:1]/14.)*(here-similar),q)).astype('f')


@lru_cache(1)
def weights():
    if not MODEL.is_file():return None
    with np.load(MODEL,allow_pickle=False) as a:return dict(a)


def predict(x,w):
    return np.clip((x-w['mu'])/w['sd'],-3.6,3.6)@w['kernel']+w['bias']


def controls(a,events,style,family,drive,w,radiated=False):
    delta=predict(design(a,events,style,family,drive),w)
    # Keep dynamics and avoid amplifying quiet clipping tails. The release
    # model still owns the decay, including the end of the last chord.
    _,mass,age,_,_=articulation(len(a),events)
    trust=np.clip((a[:,0]+38.)/23.,0.,1.)*(1.-.82*mass[:,2])
    trust*=np.clip((age+.012)/.015,0.,1.) if events[0,0]>.001 else 1.
    trust*=1.-.55*min(1.,max(0.,drive))
    smoothed=ndimage.gaussian_filter1d(delta,2.,axis=0,mode='nearest')
    # Contact and sustain have different expected brightness. Protect
    # the initial pick edge, especially on deliberately percussive sounds.
    gain=smoothed[:,1:1+v.B]
    gain=ndimage.gaussian_filter1d(gain,.58,axis=1,mode='nearest')
    if family=='electric':
        # The pickup, cabinet and reference already own the overall curve.
        # A second full phrase EQ can turn a played note into a sine tone.
        center=np.average(gain,axis=0,weights=trust+.0001)
        gain-=center[None,:]*.95
    elif family=='nylon' or radiated:
        # Keep the measured average upper register as an anchor for the
        # fingerboard. Leave the bass with the actual voicing.
        current=v.summarize(a,events)[0,1:1+v.B]
        offset=style[0,1:1+v.B]-current
        offset=ndimage.gaussian_filter1d(offset,.98,mode='nearest')
        gain+=offset.clip(-8.,8.)*(.50 if family=='nylon' else .28)
    gain*=np.array([.04,.08,.14,.25,.37,.51,.66,.75,.81,.85,.88,.89,.85,.76,.60],'f')
    gain=5.8*np.tanh(gain/5.8)*trust[:,None]
    grain=smoothed[:,1+v.B:].clip(-2.8,2.8)*trust[:,None]*(1.-.77*mass[:,:1])
    if family=='electric' or radiated:grain*=.12
    return gain,grain


def gains(p,colour,grain,reference=(),a=None,events=None,drive=0.):
    # Continuous spectral slopes. Only attenuate grain between harmonic
    # peaks when the real reference supports more pronounced partials.
    db=colour@resound.basis()
    power=p[:,:resound.BIN]
    lo=int(v.SHAPES[0])
    local=ndimage.uniform_filter1d(power,11,axis=1,mode='nearest')
    valleys=np.clip((v.db(np.maximum(local,power))-v.db(power))*.077,0.,1.)
    roll=np.repeat(np.maximum(0.,-grain),v.WIDTHS,axis=1)
    db[:,lo:]-=valleys[:,lo:]*roll*1.45
    if reference and drive<.54:
        # Condition the unvoiced component on the actual source. Measure
        # after the tone change so as not to apply a second high shelf.
        post=power*np.exp(db*(2*resound.DB))
        own=residual_stamp(post,a,events)
        if own:
            own=np.asarray(own)
            offset=np.clip(np.asarray(reference)-own,-7.,4.)
            curve=floor_db(post)
            controls=np.column_stack([np.interp(curve[:,i],own[:,i],offset[:,i])
                                       for i in range(3)])
            timing=articulation(len(a),events)[1]
            # Keep natural pick attacks, ringing harmonics and intentional
            # overdrive. Never fill an empty bin or synthesize extra hiss.
            trust=(1.-timing[:,0])*(1.-timing[:,2])*(1.-drive/.54)
            trust*=np.clip((a[:,0]+32.)/16.,0.,1.)
            controls=ndimage.gaussian_filter1d(controls*trust[:,None],3.,axis=0)
            f=np.arange(resound.BIN)
            basis=np.array([np.interp(f,[42,110,205,322,438],row)
                            for row in np.eye(5)[1:4]],'f')
            db+=(controls.astype('f')@basis)*(.23+.59*valleys)
    db[:,:lo]=0.
    db[:,-24:]*=np.linspace(1.,0.,24,dtype='f')
    # Equal energy per frame, with a shared gain for both stereo channels.
    gain=np.exp(db*resound.DB)
    norm=np.sqrt((power.sum(1)+1.e-9)/((power*gain**2).sum(1)+1.e-9))
    gain*=norm.clip(.78,1.27)[:,None]
    gain[:,:lo]=1.
    return gain.clip(.39,1.97)


def apply(y,notes,p,radiated=False):
    if (len(notes)<3 or not p.voice.values or p.selection not in ('auto','locked',p.family)
            or len(y)<SR//4 or weights() is None):return y,None
    hop=v.H*(SR//v.RATE)
    size=v.N*(SR//v.RATE)
    z=v.waves(mono(y),size,hop)
    power=v.power(z)
    observed=v.descriptors(power)
    events=v.events(notes)
    c,g=controls(observed,events,np.asarray(p.voice.values,'f'),p.family,p.drive,weights(),radiated)
    ratio=gains(power,c,g,p.inter_partial,observed,events,p.drive)
    def render(x,spectrum):return resound.add_delta(x,spectrum,ratio,hop)
    if y.ndim==1:out=render(y,z)
    else:out=np.column_stack([render(x,v.waves(x,size,hop)) for x in y.T])
    return out,dict(model=MODEL.stem,median_db=round(float(np.median(abs(c))),4))
