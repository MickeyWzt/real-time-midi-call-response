"""Learn transitions on the overall gesture stream, never invent player identities."""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,log_softmax
HOME=Path(__file__).resolve().parent

# Log-spaced attack classes with explicit room for rests.
EDGES=np.array([.165,.225,.315,.455,.655])
N=len(EDGES)+1

def state(gaps,level):
    # At event i we know the previous accent and the spacings up to i.
    a=np.clip(np.log(np.maximum(np.asarray(gaps[-6:]),.08)/.24),-1.1,1.65)
    last=a[-1] if len(a) else 0.
    prev=a[-2] if len(a)>1 else 0.
    mean=a.mean() if len(a) else 0.
    strength=np.clip(level/4.,-1.75,1.75)
    cat=np.eye(N)[np.searchsorted(EDGES,gaps[-1] if len(gaps) else .24)]
    return np.r_[1.,last,prev,mean,abs(last-prev),strength,abs(strength),mean*last,cat]

def expression(ctx,d):
    v=np.clip(np.log(max(.09,d)/.24),-1.,1.75)
    return np.r_[ctx,v,v*v,ctx[1]*v,ctx[5]*v,np.eye(N)[np.searchsorted(EDGES,d)]]

def examples(seq):
    g=np.round(np.diff([a['t'] for a in seq]),3)
    for i in range(1,len(seq)-1):
        ctx=state(g[:i],seq[i-1]['accent'])
        yield (ctx,expression(ctx,g[i]),int(np.searchsorted(EDGES,g[i])),
               seq[i]['accent'],seq[i]['drop'] if seq[i]['drop'] is not None else np.nan,
               g[i])

def arrays(rows):
    groups=[j for r in rows for j in examples(r['events'])]
    return [np.array(q) for q in zip(*groups)]

def classify(x,y,penalty=14.):
    onehot=np.eye(N)[y]
    reg=np.full((x.shape[1],1),penalty)
    reg[0]=.01
    def obj(flat):
        w=flat.reshape(x.shape[1],N)
        logp=log_softmax(x@w,axis=1)
        grad=x.T@(np.exp(logp)-onehot)+reg*w
        return (-(onehot*logp).sum()+.5*(reg*w*w).sum(),grad.ravel())
    result=minimize(obj,np.zeros(x.shape[1]*N),method='L-BFGS-B',jac=True)
    if not result.success:raise RuntimeError(result.message)
    return result.x.reshape(x.shape[1],N)

def ridge(x,y):
    ok=np.isfinite(y)
    x,y=x[ok],y[ok]
    reg=np.eye(x.shape[1])*20
    reg[0,0]=.01
    return np.linalg.solve(x.T@x+reg,x.T@y)


class Style:
    def __init__(self,params):
        self.p=params

    @classmethod
    def load(cls,path=HOME/'style.npz'):
        with np.load(path,allow_pickle=False) as z:
            return cls(dict(z))

    def probabilities(self,gaps,level):
        return softmax(state(gaps,level)@self.p['timing'])

    def predict(self,gaps,level,interval):
        a=expression(state(gaps,level),interval)
        return float(a@self.p['accent']),float(a@self.p['fade'])

    def accent_and_release(self,gaps,level,interval,rng):
        target,fall=self.predict(gaps,level,interval)
        # Restore some of the measured within-context variability without
        # hard clipping quiet notes or trying to copy absolute recording gain.
        nu=rng.normal(0.,1.,2)
        accent=np.clip(target+.65*self.p['spread'][0]*nu[0],-7.,5.)
        drop=np.clip(fall+.53*self.p['spread'][1]*nu[1],0.,18.)
        return float(accent),float(drop)

def fit(rows):
    x,a,y,v,f,t=arrays(rows)
    w=classify(x,y)
    strength=ridge(a,v)
    release=ridge(a,np.clip(f,0.,18.))
    spread=np.nanpercentile(np.abs(np.stack([v-a@strength,f-a@release])),65,axis=1)
    # An unfamiliar tempo may leave a bin empty in a small training set.
    core=np.array([np.median(t[y==i]) if (y==i).any() else default
                   for i,default in enumerate((.13,.19,.26,.38,.53,.83))])
    rates=[]
    # Distribution of the total gestures in a trailing 2 s window.
    for r in rows:
        ts=np.array([e['t'] for e in r['events']])
        for edge in np.arange(ts[0]+2,ts[-1]+.001,.25):
            rates.append(np.count_nonzero((ts>edge-2)&(ts<=edge)))
    return Style(dict(timing=w,accent=strength,fade=release,spread=spread,
                      intervals=core,prior=(np.bincount(y,minlength=N)+1)/(len(y)+N),
                      counts=np.bincount(rates,minlength=23),average=np.array([np.median(v),np.nanmedian(f)])))

def measure(est,rows):
    x,a,y,v,f,t=arrays(rows)
    p=est.p
    stats={}
    m=log_softmax(x@p['timing'],axis=1)
    stats['timing_nll']=(-np.log(p['prior'][y]),-m[np.arange(len(y)),y])
    for label,target,pred,b in [('accent_mae',v,a@p['accent'],p['average'][0]),
                               ('fall_mae',f,a@p['fade'],p['average'][1])]:
        keep=np.isfinite(target)
        stats[label]=(abs(target[keep]-b),abs(target[keep]-pred[keep]))
    return stats

def average(stats):
    return {k:dict(n=len(a),constant=round(float(a.mean()),5),learned=round(float(b.mean()),5))
            for k,(a,b) in stats.items()}

def report(rows):
    byfile={}
    allstats=[]
    for r in rows:
        held=[a for a in rows if a['sha256']!=r['sha256']]
        model=fit(held)
        s=measure(model,[r])
        allstats.append(s)
        byfile[r['key']]=average(s)
    pooled={k:[np.concatenate([s[k][i] for s in allstats]) for i in range(2)] for k in allstats[0]}
    return dict(overall=average(pooled),by_file=byfile)
