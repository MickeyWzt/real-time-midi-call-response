"""Learn per-note touch from performed velocity, overlapping voices and register."""
import json
import math
import random
import statistics
from pathlib import Path

import piano_run as e
from piano_corpus import DATA, RUN, SEED, checksum, read_corpus, span
import numpy as np
import torch
from torch import nn

# No future chord tones or target velocities are used. Feature order and units
# are shared with the browser's streaming inference.
def features(call, reply):
    levels = [n[3] for n in call]
    pitches = [n[2] for n in call]
    mean = sum(levels) / len(levels)
    scale = math.sqrt(sum((v-mean)**2 for v in levels)/len(levels))
    center = sum(pitches) / len(pitches)
    low = [v for t,d,p,v in call if p < center]
    high = [v for t,d,p,v in call if p >= center]
    def delta(part):
        return (sum(part)/len(part)-mean)/16 if part else 0
    context = [(mean-75)/30, scale/18, delta(low), delta(high), delta(levels[-6:]),
               (center-60)/18, (max(pitches)-min(pitches))/32,
               min(2., 10*len(call)/span(call))]
    history = []
    prev = None
    for t,d,p,_ in reply:
        elapsed = t - prev[0] if prev else 0
        movement = p - prev[2] if prev else 0
        active = [n[2] for n in history if n[0]+n[1] > t]
        simultaneous = [n[2] for n in history if n[0] >= t-4]
        local = [v for _,_,q,v in call if abs(q-p)<=3]
        yield context + [
            (p-60)/20, (p-center)/12, delta(local), min(2.,d/50), math.log1p(d)/4,
            min(2.,elapsed/50), movement/14, abs(movement)/14, int(not history),
            min(len(active),8)/4, min(len(simultaneous),6)/3,
            (p-min(active,default=p))/16, (p-max(active,default=p))/16,
            int(bool(history) and p==prev[2]), min(1.5,t/span(call)),
            min(1.,sum(n[0]>=t-50 for n in history)/10),
        ], mean
        prev = (t,d,p)
        history.append(prev)


def matrix(data):
    X, target, offset, groups = [], [], [], []
    for row in data:
        start = len(target)
        for (x,mean),note in zip(features(row["call"],row["response"]),row["response"]):
            X.append(x)
            target.append(note[3])
            offset.append(mean)
        groups.append((start,len(target)))
    return (torch.tensor(X, dtype=torch.float32),torch.tensor(target,dtype=torch.float32),
            torch.tensor(offset,dtype=torch.float32),groups)


@torch.inference_mode()
def assess(net, batch):
    x,y,offset,groups=batch
    pred = (offset + 16*net(x).flatten()).round().clamp(1,127)
    mae=lambda a:float((a-y).abs().mean())
    def centered(a):
        return torch.cat([a[i:j]-a[i:j].mean() for i,j in groups])
    one = centered(pred)
    truth = centered(y)
    return dict(notes=len(y),phrases=len(groups),fixed_92_mae=mae(torch.full_like(y,92)),
                call_mean_mae=mae(offset),learned_mae=mae(pred),
                within_phrase_correlation=float(torch.corrcoef(torch.stack([one,truth]))[0,1]),
                centered_std=float(one.std()),reference_centered_std=float(truth.std()))


if __name__=="__main__":
    import copy
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    rows=read_corpus()
    training=[r for r in rows if r["split"]=="train" and r["source"] in {"performance","crd","line"}]
    rng.shuffle(training)
    print("Preparing",len(training),"phrases",flush=True)
    X,Y,anchor,_=matrix(training)
    y=(Y-anchor)/16
    dev=matrix([r for r in rows if r["split"]=="valid" and r["source"] in {"performance","crd"}])
    print("Training",len(y),"notes",flush=True)
    net=nn.Sequential(nn.Linear(X.shape[1],48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    best_mae=math.inf
    history=[]
    for epoch in range(20):
        if epoch==13:
            opt.param_groups[0]["lr"]=.001
        for idx in torch.randperm(len(X)).split(2048):
            opt.zero_grad(set_to_none=True)
            guess=net(X[idx]).flatten()
            loss=nn.functional.smooth_l1_loss(guess,y[idx],beta=.65)
            loss.backward()
            opt.step()
        metrics=assess(net,dev)
        history.append(metrics)
        if metrics["learned_mae"]<best_mae:
            best_mae=metrics["learned_mae"]
            best=copy.deepcopy(net)
            best_epoch=epoch+1
        if epoch in (0,4,9,14,19):
            print(epoch+1,metrics,flush=True)
    selected=[]
    for layer in best:
        if isinstance(layer,nn.Linear):
            selected.append({"weight":layer.weight.tolist(),"bias":layer.bias.tolist()})
    out=RUN/"touch"
    out.mkdir(exist_ok=True,parents=True)
    (out/"touch.json").write_text(json.dumps(selected,separators=(",",":")),encoding="utf-8")
    final={}
    for source in ["performance","crd","line","piano"]:
        held=[r for r in rows if r["source"]==source and r["split"]=="test"]
        final[source]=assess(best,matrix(held))
        print("test",source,final[source],flush=True)
    e.dump(out/"evaluation.json",dict(training_phrases=len(training),training_notes=len(y),dev=history,
           selected_epoch=best_epoch,test=final,seed=SEED,corpus=checksum(DATA/"pairs.jsonl")))
