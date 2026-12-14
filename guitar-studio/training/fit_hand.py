"""Train the per-string attack network. No guitar-specific note dictionary in the loss."""
from __future__ import annotations

import argparse
import json
import math
import time
import numpy as np

import torch
from torch import nn
import torch.nn.functional as F

from studio.hand import BANDS,HARMONICS,OFFSETS,INDEX,POSITION,HandNet
from studio.strings import TUNING
from .hand_data import DST
from .corpus import REPORTS, MODELS

BATCH=160


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Conv1d(len(OFFSETS)*3,80,5,padding=2)
        self.second=nn.Conv1d(80,40,3,padding=1)
        self.notes=nn.Linear(40*6+18,88)
        self.local=nn.Linear(88,7)
        self.summary=nn.Linear(88,7)
        self.context=nn.Linear(7*49,112)
        self.out=nn.Linear(112,61)
        self.register_buffer("harmonics",torch.from_numpy(HARMONICS))
        self.register_buffer("coords",torch.from_numpy(POSITION))
        self.register_buffer("index",torch.from_numpy(INDEX))

    def forward(self,y):
        b=len(y)
        peak=y.amax((1,2,3),keepdim=True).clamp_min(-10.)
        x=((y-peak).clamp(-7.,0.)+4.)*.5
        h=F.silu(self.first(x.view(b,-1,BANDS)))
        h=F.silu(self.second(F.dropout1d(h,.10,self.training)))
        features=h.transpose(1,2)[:,self.harmonics].reshape(b,49,-1)
        z=F.silu(self.notes(torch.cat([features,self.coords.expand(b,-1,-1)],dim=-1)))
        z=F.dropout(z,.15,self.training)
        local=self.local(z)
        small=F.silu(self.summary(z))
        context=F.silu(self.context(small.reshape(b,-1)))
        out=self.out(F.dropout(context,.21,self.training))
        p=local[:,:,0]+out[:,:49]
        fret=local[:,:,1:].transpose(1,2).gather(2,self.index.expand(b,-1,-1))
        f=torch.cat([out[:,49:55,None],fret],dim=-1)
        return p,f,out[:,55:]

    def export(self,path,y):
        weights={}
        for name,layer in self.named_children():
            w=layer.weight.detach().cpu().numpy()
            weights[name+'_w']=w.transpose(2,1,0).reshape(-1,len(w)).copy() if w.ndim==3 else w.T.copy()
            weights[name+'_b']=layer.bias.detach().cpu().numpy()
        np.savez(path,**weights)
        with torch.no_grad():
            ref=self(y[:4])
            actual=HandNet(path).predict(y[:4].cpu().numpy())
            return max(float(np.max(abs(v.cpu().numpy()-z))) for v,z in zip(ref,actual))


def load(split,device,group='all'):
    x,y=[],[]
    for f in sorted(DST.glob(split+'_*.npz')):
        if group=='gs' and '_sim' in f.name:
            continue
        if group=='sim' and '_sim' not in f.name:
            continue
        with np.load(f,allow_pickle=False) as data:
            x.append(data['x'])
            y.append(data['y'])
    print(split,group,len(x),sum(len(i) for i in x))
    return torch.from_numpy(np.concatenate(x)).to(device),torch.from_numpy(np.concatenate(y)).long().to(device)


def batch(data,ids,training):
    b=len(ids)
    x,frets=data[0][ids],data[1][ids]
    d=ids.device
    step=torch.arange(b,device=d)
    windows=torch.arange(2,38,3,device=d)[None,:]
    if training:
        windows=windows+torch.randint(-2,3,(b,1),device=d)
    else:
        windows=windows.expand(b,-1)
    y=x[step[:,None],windows].float()/16.-15.
    if training:
        trans=torch.randint(-3,4,(b,1),device=d)
        same=(torch.rand(b,1,device=d)<.50)
        shifted=torch.where(frets>0,frets+trans,0)
        invalid=(((shifted<=0)&(frets>0))|(shifted>25)).any(1,keepdim=True)
        trans=torch.where(same|invalid,0,trans)
        frets=frets+trans*(frets>0)
        indices=torch.arange(BANDS,device=d)[None,None,None,:]-trans[:,:,None,None]
        y=y.gather(3,indices.clamp(0,BANDS-1).expand_as(y))
        eq=F.interpolate(torch.randn(b,1,8,device=d)*.52,size=BANDS,mode='linear',align_corners=False)
        y+=eq.unsqueeze(1)+torch.randn_like(y)*.125
        y=torch.maximum(y,torch.rand(b,1,1,1,device=d)*6-16+torch.randn_like(y)*.49)
    pitches=frets+torch.tensor(TUNING,device=d)[None,:]-41
    notes=torch.zeros((b,49),device=d)
    notes.scatter_add_(1,pitches.clamp(0,48),(frets>0).float())
    return y.contiguous(),(notes.clamp_max(1),frets,(frets>0).sum(1)-1)


def objective(pred,labels):
    p,f,c=pred
    notes,frets,count=labels
    pitch_loss=F.binary_cross_entropy_with_logits(p,notes,reduction='none')
    fret_loss=F.cross_entropy(f.flatten(0,1),frets.flatten(),reduction='none',label_smoothing=.006)
    return ((pitch_loss*(1+2.2*notes)).mean()*9.5+
            (fret_loss*(1.+.55*(frets.flatten()>0))).mean()+
            F.cross_entropy(c,count)*.44)


@torch.no_grad()
def evaluate(net,data):
    net.eval()
    stats=[]
    for ids in torch.arange(len(data[0]),device=data[0].device).split(BATCH):
        y,labels=batch(data,ids,False)
        p,f,c=pred=net(y)
        same=((p>.65)==(labels[0]>.5)).all(1).float()
        count=(c.argmax(-1)==labels[2]).float()
        exact=(f.argmax(-1)==labels[1]).all(1).float()
        loss=objective(pred,labels)
        stats.append(torch.stack([loss,same.mean(),count.mean(),exact.mean()]))
    a=torch.stack(stats).mean(0).cpu().numpy()
    return {k:round(float(v),5) for k,v in zip(('loss','pitches','count','frets'),a)}


def fit(args):
    device=torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=False
    train=load('train',device)
    dev=load('dev',device,'gs')
    sim=load('dev',device,'sim')
    net=Net().to(device)
    print('parameters',sum(p.numel() for p in net.parameters()))
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.008)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0026,epochs=args.epochs,
                                                steps_per_epoch=math.ceil(len(train[0])/BATCH),pct_start=.1)
    best=math.inf
    selected=0
    t=time.monotonic()
    history=[]
    for i in range(1,args.epochs+1):
        net.train()
        acc=[]
        for ids in torch.randperm(len(train[0]),device=device).split(BATCH):
            y,labels=batch(train,ids,True)
            opt.zero_grad(set_to_none=True)
            loss=objective(net(y),labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.step()
            schedule.step()
            acc.append(loss.detach())
        scores=evaluate(net,dev)
        synth=evaluate(net,sim)
        value=scores['loss']+.12*synth['loss']
        record=dict(epoch=i,train=round(torch.stack(acc).mean().item(),5),dev=scores,synth=synth)
        if value<best:
            best=value
            selected=i
            record['export_max_diff']=net.export(MODELS/'hand.npz',y)
        history.append(record)
        print(i,round(time.monotonic()-t,1),scores,synth['pitches'],'best',selected,flush=True)
        report=dict(config=vars(args),parameters=sum(p.numel() for p in net.parameters()),
                    train=len(train[0]),dev=len(dev[0]),dev_mix=len(sim[0]),best=selected,history=history)
        (REPORTS/'hand_fit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=58)
    p.add_argument('--seed',type=int,default=91377)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    fit(p.parse_args())
