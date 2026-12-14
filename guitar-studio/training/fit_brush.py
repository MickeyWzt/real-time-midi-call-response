"""Fit a second view of an attack. Split by recording/player before making time windows."""
from __future__ import annotations
import argparse
import json
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from studio.brush import OFFSETS,FOLD,INTERVALS,BrushNet
from studio.features import BANDS
from .brush_data import DST
from .corpus import MODELS,REPORTS

BATCH=192


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv1d(len(OFFSETS)*3,72,5,padding=2)
        self.refine=nn.Conv1d(72,36,3,padding=1)
        self.chroma=nn.Linear(36*6,28)
        self.relation=nn.Linear(28*12,32)
        self.pc=nn.Linear(28+32,1)
        self.activity=nn.Linear(36,6)
        self.motion=nn.Linear(6*BANDS+56,104)
        self.out=nn.Linear(104,3)
        self.register_buffer('fold',torch.from_numpy(FOLD))
        self.register_buffer('intervals',torch.from_numpy(INTERVALS))

    def forward(self,y):
        b=len(y)
        peak=y.amax((1,2,3),keepdim=True).clamp_min(-10.)
        x=((y-peak).clamp(-7.,0.)+4.)*.5
        h=F.silu(self.conv(x.reshape(b,-1,BANDS)))
        z=F.silu(self.refine(F.dropout1d(h,.11,self.training))).transpose(1,2)
        local=F.silu(self.chroma(z[:,self.fold].reshape(b,12,-1)))
        context=F.silu(self.relation(F.dropout(local,.12,self.training)[:,self.intervals].reshape(b,12,-1)))
        pc=self.pc(torch.cat([local,context],-1)).squeeze(-1)
        activity=F.silu(self.activity(z)).reshape(b,-1)
        mix=torch.cat([activity,local.mean(1),local.amax(1)],-1)
        value=F.silu(self.motion(F.dropout(mix,.12,self.training)))
        extra=self.out(F.dropout(value,.16,self.training))
        return torch.cat([pc,extra],-1)

    @torch.no_grad()
    def export(self,y):
        params={}
        for name,layer in self.named_children():
            w=layer.weight.detach().cpu().numpy()
            params[name+'_w']=w.transpose(2,1,0).reshape(-1,len(w)).copy() if w.ndim==3 else w.T.copy()
            params[name+'_b']=layer.bias.detach().cpu().numpy()
        path=MODELS/'brush.npz'
        np.savez(path,**params)
        y=y[:8]
        check=self(y).cpu().numpy()
        value=BrushNet(path).predict(y.cpu().numpy())
        return float(np.max(abs(check-value)))


def load(source,device):
    parts=[]
    for path in sorted(DST.glob(source+'*.npz')):
        with np.load(path,allow_pickle=False) as d:
            parts.append((d['x'],d['y']))
    print(source,len(parts),sum(len(p[0]) for p in parts),flush=True)
    return [torch.from_numpy(np.concatenate(x,0)).to(device) for x in zip(*parts)]


def batch(dataset,ids,augment):
    raw,y=dataset
    b=len(ids)
    device=ids.device
    t=torch.as_tensor(OFFSETS+14,device=device)[None,:]
    if augment:
        jitter=(torch.randn(b,1,device=device)*1.48).round().long().clamp(-3,2)
        t=t+jitter
    x=raw[ids[:,None],t].float()/16.-15.
    labels=y[ids]
    if augment:
        # Move the whole pitch grid and its targets together. Keep the first and
        # last bins as padding. Minimize pickup/playing-room specific shortcuts.
        shift=torch.randint(-6,7,(b,1),device=device)*(torch.rand(b,1,device=device)<.7)
        indices=(torch.arange(BANDS,device=device)[None,:]-shift).clamp(0,BANDS-1)
        x=x.gather(3,indices[:,None,None,:].expand_as(x))
        classes=(torch.arange(12,device=device)[None,:]-shift)%12
        labels[:,:12]=labels[:,:12].gather(1,classes)
        env=F.interpolate(torch.randn(b,1,8,device=device)*.59,size=BANDS,mode='linear',align_corners=False)
        x+=env[:,None,:,:]+torch.randn_like(x)*.12
        noise=torch.rand(b,1,1,1,device=device)*6.-15.+torch.randn_like(x)*.44
        x=torch.maximum(x,noise)
    return x,labels


def objective(logits,y):
    valid=y[:,13]>=0
    known=y[:,14]>=0
    bce=F.binary_cross_entropy_with_logits(logits[:,:14],y[:,:14].clamp(0,1),reduction='none')
    pitch=bce[:,:12].mean(-1)
    width=F.smooth_l1_loss(logits[:,14].sigmoid(),y[:,14]*10,beta=.10,reduction='none')
    return (pitch*(1.9+.50*y[:,12])).mean()+.33*bce[:,12].mean()+.61*(
            bce[:,13]*valid).sum()/(valid.sum()+1)+.50*(width*known).sum()/(known.sum()+1)


@torch.no_grad()
def evaluate(net,data):
    net.eval()
    preds=[]
    labels=[]
    for ids in torch.arange(len(data[0]),device=data[0].device).split(BATCH):
        x,y=batch(data,ids,False)
        preds.append(net(x))
        labels.append(y)
    logits,y=torch.cat(preds),torch.cat(labels)
    pred=logits.sigmoid()
    motion=y[:,13]>=0
    size=y[:,14]>=0
    eq=(pred>.5)==(y>.5)
    report={'loss':float(objective(logits,y)),'pc':float(eq[:,:12].all(-1).float().mean()),
            'broad':float(eq[:,12].float().mean())}
    if motion.any():
        report['direction']=float(eq[motion,13].float().mean())
    if size.any():
        report['mae_ms']=float((pred[size,14]*100-y[size,14]*1000).abs().mean())
    return {k:round(v,5) for k,v in report.items()}


def fit(args):
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(args.seed)
    train=load('train_',args.device)
    dev={key:load('dev_'+key+'_',args.device) for key in ('line','phone','sim','gs')}
    net=Net().to(args.device)
    parameters=sum(v.numel() for v in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.006)
    plan=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0025,epochs=args.epochs,
                                            steps_per_epoch=math.ceil(len(train[0])/BATCH),pct_start=.12)
    selected=0
    best=1.e12
    history=[]
    started=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        net.train()
        values=[]
        for ids in torch.randperm(len(train[0]),device=args.device).split(BATCH):
            x,y=batch(train,ids,True)
            opt.zero_grad(set_to_none=True)
            cost=objective(net(x),y)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3)
            opt.step()
            plan.step()
            values.append(cost.detach())
        scores={k:evaluate(net,d) for k,d in dev.items()}
        criterion=sum(scores[k]['loss']*v for k,v in zip(dev,(1.,1.,.90,.6)))
        item=dict(epoch=epoch,loss=round(torch.stack(values).mean().item(),6),dev=scores)
        if criterion<best:
            best=criterion
            selected=epoch
            item['export_max_diff']=net.export(x)
        history.append(item)
        print(epoch,round(time.perf_counter()-started,2),scores,'best',selected,flush=True)
        report=dict(config=vars(args),train=len(train[0]),dev={k:len(v[0]) for k,v in dev.items()},
                    parameters=parameters,best=selected,history=history)
        (REPORTS/'brush_fit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs',type=int,default=41)
    p.add_argument('--seed',type=int,default=827545)
    fit(p.parse_args())
