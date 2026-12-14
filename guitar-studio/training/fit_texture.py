"""Supervise number of strings (1,2,3,4+) and octave-specific pitch evidence."""
import json
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .corpus import MODELS, REPORTS
from .texture_data import DEST


def prepare(data,device):
    z=torch.tensor(data,device=device)
    return z[:,:-51],z[:,-51].long(),z[:,-50:-1],z[:,-1]


def loss(logits,count,pitches,weights):
    c = F.cross_entropy(logits[:,:4],count,reduction='none',label_smoothing=.015)
    p = F.binary_cross_entropy_with_logits(logits[:,4:],pitches,reduction='none')
    return ((c+1.55*(p*(1.+4.*pitches)).mean(1))*weights).mean()


def run():
    torch.manual_seed(404823)
    torch.set_num_threads(3)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    with np.load(DEST,allow_pickle=False) as z:
        sim=z['sim']
        train=prepare(np.vstack([sim[:-2800],z['gs_train'],z['scale'],z['triad']]),device)
        dev=prepare(np.vstack([sim[-2800:],z['gs_dev']]),device)
    net=nn.Sequential(nn.Linear(train[0].shape[1],160),nn.SiLU(),nn.Dropout(.14),
                      nn.Linear(160,112),nn.SiLU(),nn.Dropout(.11),nn.Linear(112,53)).to(device)
    optim=torch.optim.AdamW(net.parameters(),lr=.0025)
    plan=torch.optim.lr_scheduler.CosineAnnealingLR(optim,42,eta_min=.00012)
    best=1.e10
    chosen=0
    stats=[]
    for epoch in range(1,43):
        net.train()
        for ids in torch.randperm(len(train[0]),device=device).split(384):
            x,n,p,w=(a[ids] for a in train)
            optim.zero_grad(set_to_none=True)
            val=loss(net(x),n,p,w)
            val.backward()
            optim.step()
        plan.step()
        net.eval()
        with torch.no_grad():
            pred=net(dev[0])
            error=float(loss(pred,*dev[1:]))
            correct=(pred[:,:4].argmax(-1)==dev[1]).float()
            row=dict(epoch=epoch,loss=round(error,5),sim_acc=round(float(correct[:2800].mean()),4),
                     gs_acc=round(float(correct[2800:].mean()),4))
        stats.append(row)
        if error<best:
            best=error
            chosen=epoch
            result={}
            for i,layer in enumerate((net[0],net[3],net[6])):
                result['w'+str(i)]=layer.weight.detach().cpu().numpy().T
                result['b'+str(i)]=layer.bias.detach().cpu().numpy()
            np.savez(MODELS/'strings.npz',**result)
        if epoch%5==0:
            print(row,flush=True)
    report=dict(chosen=chosen,train=len(train[0]),dev=len(dev[0]),history=stats,
                parameters=sum(p.numel() for p in net.parameters()))
    (REPORTS/'strings_fit.json').write_text(json.dumps(report,indent=2))
    print('best',stats[chosen-1])


if __name__=='__main__':
    run()
