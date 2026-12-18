"""Pair imitation on 40 ms frames. Model selection is only on dev."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as fn
from .ear import BINS,F,HZ,PITCHES
from .model import Partner
from .paths import REPORTS, MODELS, WORK
from .data import PAIRS,T

WINDOW = 100
SEED = 1309


def dataset(split):
    rows = json.loads((REPORTS/'corpus.json').read_text(encoding='utf8'))['pairs']
    for r in rows:
        if r['split']==split:
            with np.load(PAIRS/f"{r['id']}.npz",allow_pickle=False) as f:
                yield r,f['x'],f['y']


def batches(split,device):
    lengths, X, Y, GS = [],[],[],[]
    for r,x,y in dataset(split):
        lengths.append(x.shape[1])
        X.append(torch.from_numpy(x.transpose(1,0,2)).to(device))
        Y.append(torch.from_numpy(y.transpose(1,0,2)).to(device))
        GS.append(torch.full((x.shape[1],),float(r['kind']=='gs'),device=device))
    # Index only windows fully within a pair, never across tracks.
    ends = np.cumsum(lengths)
    starts = np.concatenate([np.arange(stop-n,stop-WINDOW-10,1 if split=='train' else WINDOW)
                             for stop,n in zip(ends,lengths)])
    print(split, len(lengths),sum(lengths),'frames',len(starts),'starts',flush=True)
    return torch.cat(X),torch.cat(Y),torch.cat(GS),torch.as_tensor(starts,device=device,dtype=torch.long)


def future(y):
    # For row i the ear has read through the right edge of frame i.
    # Predict onsets in frames i+2 and i+3 = [t+40, t+120) ms.
    n = y.shape[2]-10
    a,b = y[:,:,2:n+2],y[:,:,3:n+3]
    nxt = torch.where(a[:,:,:,0:1]>0,a,b)
    count = y[:,:,2:,0].unfold(2,9,1).sum(-1)
    return nxt.flip(1),count.flip(1)/3.


def avg(z, w):
    return (z*w).sum()/w.sum().clamp_min(1)


def transpose(x,y):
    # Transpose spectra, active pitches and chord labels together.
    steps = torch.randint(-3,4,(len(x),1,1,1),device=x.device)
    def shift(t, circular=False):
        m = t.shape[-1]
        src = torch.arange(m,device=x.device)-steps
        z = t.gather(-1,(src%m).expand_as(t))
        return z if circular else z*((src>=0)&(src<m))
    x = torch.cat([shift(x[...,:BINS]),shift(x[...,BINS:2*BINS]),x[...,2*BINS:]],-1)
    y = torch.cat([y[...,:5],shift(y[...,5:T]),shift(y[...,T:],True)],-1)
    return x,y


def cost(net, data, idx, train):
    X,Y,GS,_ = data
    gs = GS[idx].view(-1,1,1)
    batch = len(idx)
    times = idx[:,None]+torch.arange(WINDOW+10,device=X.device)
    x = X[times[:,:WINDOW]].transpose(1,2)
    y = Y[times].transpose(1,2)
    role_label = torch.zeros_like(x[...,0])
    role_label[:,0] = 1
    role_weight = torch.ones_like(role_label)
    if train:
        x,y = transpose(x,y)
        # Swap an aligned pair mid-window. This teaches recovery, not the
        # intention behind a change. Do not relabel a human intent.
        cut = torch.randint(24,152,(batch,1,1),device=x.device)
        pos = torch.arange(WINDOW+10,device=x.device)-cut
        late = pos>=0
        x = torch.where(late[:,:,:WINDOW,None],x.flip(1),x)
        y = torch.where(late[:,:,:,None],y.flip(1),y)
        role_label = torch.where(late[:,:,:WINDOW],1-role_label,role_label)
        role_weight = ((pos<0)|(pos>=7))[:,:,:WINDOW].float()
        # Gain augmentation plus separate missing-part ablations.
        x[:,:,:,-2] += torch.randn(batch,2,1,device=x.device)*.24
        drop = torch.rand(batch,1,1,device=x.device)
        mask = torch.cat([drop>.13,drop<.87],1).float()
        x = x*mask.unsqueeze(-1)
    else:
        mask = torch.ones(batch,2,1,device=x.device)
    out, lead, hearing, pulse = net(x)
    nxt, count = future(y)
    gs_mask = gs*mask
    onset = nxt[:,:,:,0]
    gesture = onset*gs
    role_loss = avg(fn.binary_cross_entropy_with_logits(lead,role_label,reduction='none')*role_weight,gs_mask.expand_as(lead))
    attack = fn.binary_cross_entropy_with_logits(out[:,:,:,0],onset)
    horizons = y[:,:,1:,0].unfold(2,10,1).flip(1)
    pattern = torch.stack([horizons[...,i:i+2].amax(-1) for i in (0,1,2,3,4,6,8)],-1)
    rhythm = fn.binary_cross_entropy_with_logits(pulse,pattern)
    quick = fn.binary_cross_entropy_with_logits(pulse[...,1],onset)
    density = fn.mse_loss(out[:,:,:,1].sigmoid(),count)
    poly = avg(fn.binary_cross_entropy_with_logits(out[:,:,:,2],nxt[:,:,:,1],reduction='none'),gesture)
    length = avg((out[:,:,:,3].sigmoid()-nxt[:,:,:,2].sqrt()/1.3).square(),gesture)
    gain = avg((out[:,:,:,4].sigmoid()-nxt[:,:,:,3]).square(),onset)
    pcs = avg(fn.binary_cross_entropy_with_logits(out[:,:,:,5:],nxt[:,:,:,T:],reduction='none',
                                                  pos_weight=x.new_tensor(4.)).mean(-1),gesture)
    pitch_raw = fn.binary_cross_entropy_with_logits(hearing,y[:,:,:WINDOW,5:T],reduction='none',pos_weight=x.new_tensor(5.))
    pitch = avg(pitch_raw.mean((-1,-2))[:,:,None],gs_mask)
    loss = 1.5*attack+1.7*quick+2*rhythm+1.4*density+.36*poly+length+gain+.57*pcs+.35*role_loss+1.6*pitch
    return loss,torch.stack([loss,attack,role_loss,poly,pitch,pcs,quick,rhythm]).detach()


def fit(epochs=26, batch=48):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    net = Partner().to(device)
    params = sum(i.numel() for i in net.parameters())
    print('Partner',params,device,flush=True)
    train,dev = batches('train',device),batches('dev',device)
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.009)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00035)
    steps = max(1,int(len(train[0])*2.4/batch/WINDOW))
    history, best, start, best_epoch = [],1e6,time.time(),0
    for epoch in range(1,epochs+1):
        net.train()
        vals = []
        # Variable start, random meeting context. Use both directions once.
        for _ in range(steps):
            indices = torch.randint(len(train[-1]),(batch,),device=device)
            opt.zero_grad(set_to_none=True)
            loss,v = cost(net, train, train[-1][indices], True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.2)
            opt.step()
            vals.append(v)
        sched.step()
        net.eval()
        with torch.no_grad():
            stats = torch.stack([cost(net,dev,idx,False)[1] for idx in dev[-1].split(batch)]).mean(0).cpu().tolist()
        history.append(dict(epoch=epoch,train=torch.stack(vals).mean(0).cpu().tolist(),dev=stats))
        if stats[0]<best:
            best, best_epoch = stats[0],epoch
            weights = {k:v.cpu().clone() for k,v in net.state_dict().items()}
            torch.save(weights,WORK/'best.pt')
        print(epoch, 'train %.4f'%history[-1]['train'][0],'dev',np.round(stats,4),'best',best_epoch,
              round(time.time()-start,1),'s',flush=True)
    torch.save(weights,MODELS/'partner.pt')
    doc = dict(seed=SEED,parameters=params,batch=batch,epochs=epochs,steps=steps,window=WINDOW,
               columns=['loss','attack','role','multi','pitch','next_pc','pulse','rhythm'],best=best_epoch,log=history)
    (REPORTS/'fit.json').write_text(json.dumps(doc,indent=2),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=26)
    fit(parser.parse_args().epochs)
