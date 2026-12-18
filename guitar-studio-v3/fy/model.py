"""Streaming policy. Sequence order at the boundary is always [person, self]."""
import torch
from torch import nn
import torch.nn.functional as fn
from .ear import F, PITCHES, BINS

class Pulse(nn.Module):
    """A separate, pitch-independent timing model. Use 2.4 s of recent attacks
    to compare candidate spacings, including both straight and swung playing."""
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(13,24),nn.SiLU(),nn.Linear(24,4))
        self.grid = nn.Sequential(nn.Linear(60*2,56),nn.SiLU(),nn.Dropout(.18))
        self.time = nn.GRU(64,48,batch_first=True)
        self.logits = nn.Linear(48,7)

    def forward(self,x,memory=None):
        b,_,n,_ = x.shape
        d = x[:,:,:,BINS:2*BINS].reshape(b,2,n,6,12).mean(-1)
        mass = x[:,:,:,:BINS].mean(-1,keepdim=True)
        fresh = self.local(torch.cat([d*5,mass,x[:,:,:,-6:]],-1))
        strength = (d.mean(-1)*5 + x[:,:,:,-6:-2].relu().mean(-1)).clamp(0,2)
        context = fn.pad(strength,(59,0)) if memory is None else torch.cat([memory[0],strength],-1)
        base = context.unfold(-1,60,1)
        z = self.grid(torch.cat([base,base.flip(1)],-1))
        events = torch.cat([fresh,fresh.flip(1),z],-1)
        state,hidden = self.time(events.reshape(b*2,n,-1),None if memory is None else memory[1])
        return self.logits(state).view(b,2,n,7),(context[:,:,-59:].clone(),hidden)


class Partner(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(F,112),nn.LayerNorm(112),nn.SiLU(),nn.Dropout(.12))
        self.ear = nn.GRU(112,80,batch_first=True)
        self.hearing = nn.Linear(192,PITCHES)
        self.role = nn.Linear(80,1)
        # Permutation is explicit. Both directions share all weights.
        self.joint = nn.GRU((80+18)*2,112,batch_first=True)
        self.decide = nn.Sequential(nn.Linear(112,80),nn.SiLU(),nn.Dropout(.12),nn.Linear(80,17))
        self.pulse = Pulse()

    def forward(self, x, state=None, stream=False):
        # [batch, two guitars, frames, features]. No batch or temporal normalizer.
        b, _, n, _ = x.shape
        v = x.reshape(b*2,n,F)
        fast = v[:,:,BINS:2*BINS].reshape(2*b,n,12,6).mean(-1)
        e = self.inp(v)
        ear, h = self.ear(e, None if state is None else state[0])
        hear = self.hearing(torch.cat([e,ear],-1)).view(b,2,n,-1)
        lead = self.role(ear).view(b,2,n)
        z = torch.cat([ear,fast,v[:,:,-6:]],dim=-1).view(b,2,n,-1)
        pair = torch.cat([z,z.flip(1)],-1).view(2*b,n,-1)
        z, s = self.joint(pair, None if state is None else state[1])
        y = self.decide(z).view(b,2,n,-1)
        pulse,rhythm = self.pulse(x,None if state is None else state[2])
        if stream:
            return policy(y,pulse), lead, hear, (h,s,rhythm)
        return y, lead, hear, pulse


def policy(y,pulse):
    z = y.clone()
    z[...,0] = .75*pulse[...,1] + .25*y[...,0]
    return z
