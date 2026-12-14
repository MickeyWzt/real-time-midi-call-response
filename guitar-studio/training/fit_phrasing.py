"""Fit a compact GRU for conditional performance decisions. Test once after selection."""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from studio.phrase_net import DIMS, HEADS, WIDTH, PhraseNet
from .corpus import MODELS, REPORTS
from .phrases import DATA

COEFFICIENTS = (1., 1., .68, .48, .46, .60)
WINDOW, BS = 48, 24


def load(split):
    with np.load(DATA,allow_pickle=False) as pack:
        return [(pack[k],pack[k[:-1]+'y']) for k in sorted(pack.files)
                if k.startswith(split+'_') and k.endswith('_x')]


def priors(train):
    y = np.concatenate([row[1] for row in train])
    p = []
    for i,n in enumerate(DIMS):
        a = y[:,i]
        c = np.bincount(a[a>=0],minlength=n) + 1
        p.append(np.log(c / c.sum()))
    return np.concatenate(p).astype('f')


def batches(data,rng,device):
    chunks = []
    for x,y in data:
        first = -rng.integers(0,WINDOW//2) if rng is not None else 0
        for j in range(first,len(x),WINDOW):
            a,b = max(j,0), min(j+WINDOW,len(x))
            if a>=b:
                continue
            chunks.append((x[a:b],y[a:b]))
    if rng is not None:
        rng.shuffle(chunks)
    for i in range(0,len(chunks),BS):
        pairs = chunks[i:i+BS]
        xt = np.zeros((len(pairs),WINDOW,WIDTH),'f')
        yt = np.full((len(pairs),WINDOW,len(DIMS)),-1,dtype='int64')
        for j,(x,y) in enumerate(pairs):
            xt[j,:len(x)] = x
            yt[j,:len(y)] = y
        if rng is not None:
            # Leave relative intervals intact while varying register and beat.
            xt[:,:,-8:-6] += rng.normal(0.,.12,(len(pairs),1,1))
            xt[:,:,-3] += rng.normal(0.,.06,(len(pairs),1))
        yield torch.from_numpy(xt).to(device), torch.from_numpy(yt).to(device)


class Net(nn.Module):
    def __init__(self, units):
        super().__init__()
        self.rnn = nn.GRU(WIDTH, units, batch_first=True)
        self.head = nn.Linear(units,sum(DIMS))

    def forward(self,x):
        h,_ = self.rnn(F.dropout(x, .075, self.training))
        return self.head(F.dropout(h,.17,self.training))

    def snapshot(self, prior):
        r=self.rnn
        return dict(wi=r.weight_ih_l0.T.cpu().detach().numpy().copy(),
                    wh=r.weight_hh_l0.T.cpu().detach().numpy().copy(),
                    bi=r.bias_ih_l0.cpu().detach().numpy().copy(),
                    bh=r.bias_hh_l0.cpu().detach().numpy().copy(),
                    wo=self.head.weight.T.cpu().detach().numpy().copy(),
                    bo=self.head.bias.cpu().detach().numpy().copy(),prior=prior)


def objective(out,y):
    losses = []
    for i,logit in enumerate(out.split(DIMS,-1)):
        v = F.cross_entropy(logit.flatten(0,1), y[:,:,i].flatten(), reduction='sum',
                            ignore_index=-1, label_smoothing=.028)
        losses.append(COEFFICIENTS[i]*v/(y[:,:,i]>=0).sum().clamp_min(1))
    return sum(losses)


@torch.no_grad()
def validate(model,data,device):
    model.eval()
    out = [float(objective(model(x),y)) for x,y in batches(data,None,device)]
    return np.mean(out).item()


def assess(net, data):
    result = {name:[] for name in HEADS}
    prior = np.split(net.prior,np.cumsum(DIMS)[:-1])
    for x,y in data:
        state = None
        for inp, row in zip(x,y):
            state, pred = net.step(inp,state)
            for name,lab,guess,base in zip(HEADS,row,pred,prior):
                if lab>=0:
                    result[name].append((-guess[lab],-base[lab],lab==guess.argmax(),lab==base.argmax()))
    output = {}
    for name,values in result.items():
        out = dict(zip(['nll','frequency_nll','accuracy','frequency_accuracy'],
                       np.round(np.mean(values,axis=0),5).tolist()))
        out['count'] = len(values)
        output[name] = out
    return output


def main(args):
    dev, train = load('dev'), load('train')
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    p = MODELS / (args.name+'.npz')
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = False
    net = Net(args.units).to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0035,weight_decay=.015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.00016)
    print('parameters',sum(p.numel() for p in net.parameters()))
    stats = []
    start = time.monotonic()
    prev, best = math.inf, 0
    for epoch in range(1,args.epochs+1):
        net.train()
        losses = []
        for x,y in batches(train,rng,args.device):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net(x),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.6)
            optimizer.step()
            losses.append(loss.detach())
        scheduler.step()
        check = validate(net,dev,args.device)
        record = dict(epoch=epoch,train=round(float(torch.stack(losses).mean()),5), dev=round(check,5))
        stats.append(record)
        if check<prev:
            prev = check
            best = epoch
            np.savez(p,**net.snapshot(priors(train)))
            runtime = PhraseNet(p)
            with torch.no_grad():
                example = x[:1].cpu().numpy()[0]
                h = None
                for row in example:
                    h, logp = runtime.step(row,h)
                expected = torch.cat([F.log_softmax(a,-1) for a in net(x[:1])[0,-1].split(DIMS,-1)])
                record['export_max_diff'] = float(np.max(abs(expected.cpu().numpy()-np.concatenate(logp))))
        if epoch%4==0 or epoch==1:
            print(round(time.monotonic()-start,1),record, 'best',best,flush=True)
    runtime = PhraseNet(p)
    report = dict(config=vars(args),parameters=sum(p.numel() for p in net.parameters()),selected_epoch=best,
                  history=stats,dev=assess(runtime,dev), train_sequences=len(train), train_pairs=sum(len(x) for x,y in train))
    if args.test:
        report['test'] = assess(runtime,load('test'))
    (REPORTS / (args.name+'_fit.json')).write_text(json.dumps(report,indent=2))
    print(json.dumps(report.get('test',report['dev']),indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=64)
    p.add_argument('--units',type=int,default=112)
    p.add_argument('--seed',type=int,default=28951)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--test',action='store_true')
    p.add_argument('--name',default='phrasing')
    main(p.parse_args())
