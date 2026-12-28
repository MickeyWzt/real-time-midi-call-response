from functools import lru_cache
import numpy as np
from fy.paths import MODELS
PATH=MODELS/'repick06.npz'
@lru_cache(maxsize=1)
def model():
    with np.load(PATH,allow_pickle=False) as d:
        return dict(d)

def target(m,prev,rng):
    group=m.kind in ('pick','tremolo')
    w=model()
    # The conditional mean lost to "same as before" on dev. Retain only the
    # scatter and the within-pair correlation, not a claim about direction.
    y=w['L'][int(group)]@np.clip(rng.normal(size=2),-1.55,1.55)
    # The planner has already expressed dynamics. Add just the residual;
    # keep the shape of tremolo and deliberate crescendos intact.
    delta=20.*np.log10(m.velocity/prev.velocity)
    accent=float(np.clip(.30*(y[0]-delta),-1.52,1.38))
    tint=float(np.clip(.56*y[1],-3.1,3.1))
    return accent,tint
