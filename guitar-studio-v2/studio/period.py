"""Predict the hand's next return without accumulating a noisy single lag.

For a strongly regular performance compare the continuous trend with a
discrete click hypothesis. A click must fit multiple touches, the acoustic
pulse and their scatter. No file metadata enters the clock. As evidence
grows we can distinguish a nearby free rate from a metronome setting.
"""
import numpy as np

def project(t,slots,period,beats,*,nominal=True):
    # Fit all repeated positions jointly, allowing e.g. every second
    # position to be late. Do not regress a swung upbeat to an even eighth.
    i=np.asarray(slots,dtype=int)
    centered=t-t[0]
    groups=np.unique(i)
    if len(t)<6 or len(groups)<2 or period<=.35:return period,0.
    disp=np.zeros(len(t));stamp=np.zeros(len(t))
    visits=0
    for label in groups:
        sel=i==label
        count=sel.sum()
        if count<2:continue
        block=centered[sel]
        turns=np.rint((block-block[0])/period)
        if not np.ptp(turns):continue
        disp[sel]=turns-np.mean(turns)
        stamp[sel]=block-np.mean(block)
        visits+=count-1
    den=float(disp@disp)
    if den<1.7 or visits<3:return period,0.
    slope=float((disp@stamp)/den)
    scale=lambda c:np.maximum(.008,np.median(abs(c))/.675)
    sigma=scale(stamp-slope*disp)
    for _ in range(2):
        w=np.minimum(1.,2.*sigma/np.maximum(.0001,abs(stamp-slope*disp)))
        den=max(.001,float((disp*w)@disp))
        slope=float((stamp*w)@disp/den)
    if abs(slope/period-1.)>.035:return period,0.
    beats=np.asarray(beats,float)
    if np.any(beats<.138) or not np.isfinite(beats).all():return period,0.
    mult=round(period/beats[-1]*2.)/2.
    rate=period/max(.5,mult)
    estimate=.62*period+.38*slope
    if not .91<rate/beats[0]<1.09 or abs(rate/beats[-1]-1.)>.041:return estimate,0.
    # The local and long estimate are partially correlated with the
    # lag so they must not be treated as independent extra measurements.
    center=estimate*.66+mult*(.14*beats[0]+.20*beats[-1])
    drift=abs(beats[0]-beats[-1])/max(.15,rate)
    if not nominal or drift>.028 or abs(center/period-1.)>.016:return float(estimate),0.
    # Compare a point mass plus a broad continuous background. Repeated
    # click recordings may be made at any integer bpm. Naturally played
    # rubato, ternary figures and fractional odd bars retain their trend.
    cycles=(t[-1]-t[0])/period
    if mult<.9 or mult%1 or len(t)<6 or cycles<1.88:return float(estimate),0.
    click=60.*mult/center
    units=np.unique(np.r_[np.arange(round(click)-4,round(click)+5),round(click/10)*10])
    units=units[units>30.]
    model=60*mult/units
    # Uncertainty in the rate, not the spread of a single hand contact.
    sig=float(np.clip((sigma+.0095)/np.sqrt(den),.0024*center,.0115*center))
    bpm_sd=click*sig/center
    likelihood=np.exp(-.5*((center-model)/sig)**2)
    # A regular recording may also be following a continuously varying
    # clock. Evidence for that explanation grows with recent drift.
    odds=.26+1.7*(units%5==0)+4.1*(units%10==0)
    reliability=float(np.exp(-.5*(drift/.012)**2)*min(1.,visits/5))
    weights=odds*likelihood*reliability
    broad=.54*max(.52,bpm_sd)+2.5*(1.-reliability)
    fitted=float((model@weights+center*broad)/(broad+weights.sum()))
    return fitted,float(weights.sum()/(weights.sum()+broad))

def refine(valid,feel,period,start,groups):
    by_id={}
    for label,items in enumerate(groups):
        for _,p in items:by_id[id(p)]=label
    accepted=[p for p in valid if id(p) in by_id]
    if len(accepted)<6:return period,.0
    t=np.array([p.t for p in accepted])
    bin_id=np.array([by_id[id(p)] for p in accepted])
    return project(t,bin_id,period,(getattr(feel,'beat',feel.local),feel.local))
