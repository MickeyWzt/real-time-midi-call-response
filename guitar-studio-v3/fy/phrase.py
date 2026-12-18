"""Learn relative melody motion over a partner's preceding chord tones."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn
from .paths import MODELS, REPORTS
from .data import T
from .ear import HZ

FOLD = np.eye(12)[np.arange(40,85)%12]


from .cpu import context


class Phrase(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(51,64),nn.SiLU(),nn.Dropout(.22))
        self.step = nn.GRU(64,56,batch_first=True)
        self.head = nn.Linear(56,28)

    def forward(self,x,state=None):
        u,s = self.step(self.emb(x),state)
        return self.head(u),s


def sequences(split):
    from .train import dataset
    from scipy.signal import lfilter
    result = []
    for r,x,y in dataset(split):
        if r['kind']!='gs':
            continue
        events = np.flatnonzero(y[1,:,0])
        # Recover the highest pitch from the onset label and its own active-note
        # targets. These are teacher actions, never available to the live decoder.
        top = []
        for j in events:
            active = y[1,j:min(len(y[1]),j+3),5:T].max(0)
            candidates = np.flatnonzero((active>0)&(np.arange(40,85)%12==y[1,j,4]))
            if len(candidates):
                top.append((j,40+int(candidates[-1])))
        chroma = y[0,:,5:T]@FOLD
        short = lfilter([.17],[1.,-.83],chroma,axis=0)
        long = lfilter([.009],[1.,-.991],short,axis=0)
        seq = []
        for k in range(2,len(top)-1):
            j,p = top[k]
            last,prev = top[k-1]
            # Active note labels are aligned to the ear. Also withhold two frames
            # before the upcoming gesture to mirror the inference lead time.
            h = max(0,j-2)
            features = context(short[h],long[h],prev,top[k-2][1],(j-last)/HZ)
            seq.append((features,int(np.clip(p-prev,-12,12))+12,min(1.,(top[k+1][0]-j)/HZ),
                        min(1.,y[1,j,2]),y[1,j,3]))
        if seq:
            result.append(seq)
    return result


def pad(seqs,device):
    n = max(map(len,seqs))
    x = np.zeros((len(seqs),n,51),'f')
    y = np.full((len(seqs),n,4),-1,'f')
    for i,s in enumerate(seqs):
        for j,(v,*t) in enumerate(s):
            x[i,j],y[i,j] = v,t
    return torch.from_numpy(x).to(device),torch.from_numpy(y).to(device)


def loss(net,batch):
    x,y = batch
    out,_ = net(x)
    mask = y[:,:,0]>=0
    labels = y[:,:,0].long()
    motion = fn.cross_entropy(out[:,:,:25].transpose(1,2),labels,ignore_index=-1)
    a = out[:,:,25:].sigmoid()-y[:,:,1:]
    expr = (a.square()*mask.unsqueeze(-1)).sum()/mask.sum()
    return motion+2*expr, motion


def fit():
    torch.manual_seed(112)
    torch.set_num_threads(2)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    train,valid = (pad(sequences(k),dev) for k in ('train','dev'))
    net = Phrase().to(dev)
    opt = torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.025)
    best,log = 1e6,[]
    for epoch in range(1,61):
        net.train()
        for idx in torch.randperm(len(train[0]),device=dev).split(20):
            opt.zero_grad(set_to_none=True)
            val,_ = loss(net,[v[idx] for v in train])
            val.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        with torch.no_grad():
            a,b = (float(v) for v in loss(net,valid))
            log.append([epoch,a,b])
            if a<best:
                best,at = a,epoch
                state = {k:v.cpu().clone() for k,v in net.state_dict().items()}
    torch.save(state,MODELS/'phrase.pt')
    labels = [d[1][:,:,0].cpu().numpy().astype(int) for d in (train,valid)]
    tr,va = [z[z>=0] for z in labels]
    prior = np.bincount(tr,minlength=25)+1
    prior = prior/prior.sum()
    doc = dict(train=len(tr),dev=len(va),best=at,dev_nll=log[at-1][2],
               constant_nll=float(-np.log(prior[va]).mean()),history=log)
    print({k:v for k,v in doc.items() if k!='history'})
    (REPORTS/'phrase.json').write_text(json.dumps(doc,indent=2),encoding='utf8')


class Motion:
    def __init__(self):
        self.net = Phrase()
        self.net.load_state_dict(torch.load(MODELS/'phrase.pt',map_location='cpu',weights_only=True))
        self.net.eval()
        self.state = None

    @torch.inference_mode()
    def predict(self,short,long,line,gap):
        p = line[-1] if line else 65
        prev = line[-2] if len(line)>1 else p
        x = context(short,long,p,prev,gap)
        out,self.state = self.net(torch.from_numpy(x)[None,None],None if gap>2 else self.state)
        return out[0,0,:25].log_softmax(-1).numpy(),out[0,0,25:].sigmoid().numpy()


if __name__=='__main__':
    fit()
