"""Multitask convnet, trained from scratch on 10 ms frames. Run as a module."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from studio.features import BACK, BANDS, FPS, FUTURE
from studio.detect import Ear
from .corpus import CACHE, MODELS, REPORTS

LEFT = BACK + 10
WIDTH = 112
CHANNELS = BANDS*2
BATCH = 64


def targets(n, labels):
    rows = np.zeros((n,15), 'f')
    rows[:,2] = -1
    for x in labels:
        t = x[0] * FPS
        low, hi = max(0, int(t)-5), min(n, int(t)+6)
        if hi <= low:
            continue
        g = np.exp(-.5*((np.arange(low,hi) - t)/1.65)**2)
        view = rows[low:hi]
        mask = g > view[:,0]
        view[mask,0] = g[mask]
        view[mask,1:] = x[1:]
    return rows


def load_data(split, device):
    # Keep cache on host while assembling. Only the compact, half-precision
    # arrays reside on the GPU during training.
    arrays, labels, starts = [], [], []
    counts = Counter()
    at = 0
    for p in sorted(CACHE.glob(split+'_*.npz')):
        with np.load(p,allow_pickle=False) as data:
            x = data['x'].reshape(-1,CHANNELS)
            y = data['y']
        rows = targets(len(x), y)
        arr = np.pad(x, ((LEFT,WIDTH+FUTURE), (0,0)), constant_values=-18.)
        arrays.append(arr)
        labels.append(np.pad(rows.astype('float16'), ((LEFT,WIDTH+FUTURE), (0,0))))
        starts += list(range(at,at+len(x), WIDTH))
        at += len(arr)
        counts[p.name.split('_')[1]] += len(y)
    print(split, 'examples', dict(counts),'frames padded', at, flush=True)
    return (torch.from_numpy(np.vstack(arrays)).to(device), torch.from_numpy(np.vstack(labels)).to(device),
            torch.tensor(starts, device=device), dict(counts))


def get_batch(data, idx, augment):
    x, y, starts, _ = data
    device, b = x.device, len(idx)
    ids = starts[idx,None]+torch.arange(LEFT+WIDTH+FUTURE,device=device)
    if augment:
        ids += torch.randint(0, WIDTH//2, (b,1),device=device)
        ids = ids.clamp_max(len(x)-1)
    a = x[ids].float().view(b,-1,2,BANDS)
    lab = y[ids[:,LEFT:LEFT+WIDTH]].float()
    if augment:
        shift = torch.randint(-5,6,(b,1,1,1),device=device)
        shift *= (torch.rand(b,1,1,1,device=device)<.65)
        bands = (torch.arange(BANDS,device=device)-shift).clamp(0,BANDS-1)
        a = torch.gather(a,3,bands.expand_as(a))
        idx = (torch.arange(12,device=device)-shift.view(b,1,1))%12
        lab[:,:,3:] = torch.gather(lab[:,:,3:],2,idx.expand(b,WIDTH,12))
        eq = torch.randn(b,1,6,device=device) * .58
        a += F.interpolate(eq,size=BANDS,mode='linear',align_corners=False).unsqueeze(1)
        a += torch.rand(b,1,1,1,device=device)*2.-1.35
        a += torch.randn_like(a)*.12
        noise = torch.rand(b,1,1,1,device=device)*6.-14.
        a = torch.maximum(a,noise+torch.randn_like(a)*.45)
    a = a.flatten(2)
    peak = F.max_pool1d(a.amax(2).unsqueeze(1),11,1).transpose(1,2)
    feat = ((a[:,10:]-peak.clamp_min(-10.)).clamp(-7.,0.)+4.)*.5
    return feat.transpose(1,2).contiguous(), lab


class ConvEar(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        recipe = [(CHANNELS,width,1,1), (width,width,5,1), (width,width,5,1),
                  (width,width,5,2), (width,width,5,2), (width,15,1,1)]
        self.convs = nn.ModuleList([nn.Conv1d(a,b,k,dilation=d, bias=(b==15)) for a,b,k,d in recipe])
        self.bns = nn.ModuleList([nn.BatchNorm1d(b) for a,b,k,d in recipe[:-1]])

    def forward(self, x):
        for layer,bn in zip(self.convs,self.bns):
            x = F.silu(bn(layer(x)))
            x = F.dropout1d(x, .085, self.training)
        return self.convs[-1](x).transpose(1,2)

    def export(self, path, sample):
        self.eval()
        d = dict(dilations=np.array([c.dilation[0] for c in self.convs]),future=np.array(FUTURE))
        for i,c in enumerate(self.convs):
            if i<len(self.bns):
                c = torch.nn.utils.fusion.fuse_conv_bn_eval(c,self.bns[i])
            d[f'w{i}'] = c.weight.detach().cpu().numpy()
            d[f'b{i}'] = c.bias.detach().cpu().numpy()
        np.savez(path,**d)
        with torch.no_grad():
            check = self(sample[:1])[0].cpu().numpy()
            side = Ear(path).logits(sample[0].cpu().numpy().T, pad=False)
        return float(np.abs(check-side).max())


def objectives(logits, y):
    impulse = y[:,:,0]
    direction = y[:,:,2]
    active = impulse
    supervised = active * (direction >= 0.) * y[:,:,1]
    bce = F.binary_cross_entropy_with_logits(logits, y.clamp_min(0.), reduction="none")
    loss = (bce[:,:,0].mean()*3.0 +
            (active*bce[:,:,1]).sum()/(active.sum()+1.)*.5 +
            (supervised*bce[:,:,2]).sum()/(supervised.sum()+1.)*.58 +
            (active*bce[:,:,3:].mean(2)).sum()/(active.sum()+1.)*1.0)
    return loss


@torch.no_grad()
def evaluate(net, dev):
    net.eval()
    sums = []
    obs, ref = [], []
    for idx in torch.arange(len(dev[2]),device=dev[0].device).split(BATCH):
        x,y = get_batch(dev,idx,False)
        logits = net(x)
        sums.append(objectives(logits,y).item())
        obs.append(logits.sigmoid())
        ref.append(y)
    z, y = torch.cat(obs), torch.cat(ref)
    center = y[:,:,0]>.95
    multi = center & (y[:,:,1]>.5)
    known = multi & (y[:,:,2]>=0)
    def acc(i,mask):
        return round(((z[:,:,i]>.5)==(y[:,:,i]>.5))[mask].float().mean().item(),4)
    return {"loss":round(float(np.mean(sums)),5), "type_at_label":acc(1,center),
            "direction_at_label":acc(2,known), "peak_at_label":round(float(z[:,:,0][center].mean()),4)}


def main(args):
    global LEFT, FUTURE
    # All models use the same 25-frame receptive field. Lighter models
    # move its center towards the present for provisional live indicators.
    FUTURE=args.future
    LEFT=24-FUTURE+10
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type=='cuda':
        print(torch.cuda.get_device_name(0))
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    train = load_data('train',device)
    dev = load_data('dev',device)
    net = ConvEar(args.width).to(device)
    print('parameters',sum(p.numel() for p in net.parameters()),flush=True)
    optim = torch.optim.AdamW(net.parameters(), lr=.0025,weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.0027, total_steps=args.epochs*math.ceil(len(train[2])/BATCH),
                                                  pct_start=.10,anneal_strategy='cos')
    best = float('inf')
    history = []
    start = time.monotonic()
    for epoch in range(1,args.epochs+1):
        net.train()
        running = []
        for idx in torch.randperm(len(train[2]),device=device).split(BATCH):
            x,y = get_batch(train,idx,True)
            logits = net(x)
            loss = objectives(logits,y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
            optim.step()
            schedule.step()
            running.append(loss.detach())
        results = evaluate(net,dev)
        results.update(epoch=epoch,training_loss=round(torch.stack(running).mean().item(),5))
        if results['loss'] < best:
            best = results['loss']
            results['max_export_diff'] = net.export(MODELS/(args.name+'.npz'), x)
        print(epoch, round(time.monotonic()-start,1), results, flush=True)
        history.append(results)
        info = dict(config=vars(args),train=train[3],dev=dev[3],history=history,
                    parameters=sum(p.numel() for p in net.parameters()))
        (REPORTS/(args.name+'_fit.json')).write_text(json.dumps(info, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs', type=int, default=38)
    p.add_argument('--width', type=int, default=96)
    p.add_argument('--name', default='ear')
    p.add_argument('--future', type=int,choices=range(0,13),default=6)
    p.add_argument('--seed', type=int, default=11871)
    main(p.parse_args())
