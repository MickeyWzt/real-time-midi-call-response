"""Short horizon prediction on measured on-beats only, with no backing track."""
from . import pocket
import numpy as np

def propose(events,feel,planned,earliest,compare=True):
    window=pocket.clocks(events,feel)
    if window is None:return planned,planned
    h=int(round((planned-window[-1])/feel.local))
    if h<1 or h>pocket.FUTURE:return planned,planned
    if abs((planned-window[-1])/feel.local-h)>.24:return planned,planned
    x,base,pulse,width=pocket.design(window)
    if width[0]>1.57 or abs(pulse[0]/feel.local-1.)>.157:return planned,planned
    adjust=lambda c:max(earliest,float(planned+np.clip((c-planned)*.72,-.031,.049)))
    linear=adjust(base[0,h-1])
    if not compare:return linear,planned
    predicted,uncertainty=pocket.network(x,pocket.model())
    paired=adjust(base[0,h-1]+.036*predicted[0,h-1])
    return linear,paired

def place(events,feel,planned,earliest):
    # Linear extrapolation transferred as well or better across the two
    # guitar development sets. Do not load the jazz model at performance.
    return propose(events,feel,planned,earliest,False)[0]
