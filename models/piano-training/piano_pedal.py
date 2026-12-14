"""Estimate a short acoustic extension at key-off from real MAESTRO sustain (CC64)."""
import bisect
import copy
import csv
import json
import math
import zipfile
from collections import defaultdict
import piano_run as e
from piano_corpus import RUN, SEED, MAESTRO, CHECKSUMS, Score, checksum, as_notes, read_corpus
import torch
from torch import nn

MAX_TICKS=36
OUT=RUN/"pedal"


def features(note, history):
    t,d,p,v=note
    end=t+d
    local=[n for n in history if end-100 <= n[0] <= end]
    sustained=[n for n in history if n[0]<=end and n[0]+n[1]>end]
    nearby=[n for n in local if end-n[0]<=20]
    pitches=[n[2] for n in sustained]
    cluster=[n[2] for n in history if abs(n[0]-t)<=4 and n[0]<=end]
    def delta(a):return (p-min(a,default=p))/24
    return [(p-60)/24,(v-70)/32,math.log1p(d)/4,min(2,d/50),
            min(10,len(sustained))/5,min(22,len(local))/12,min(12,len(nearby))/5,
            min(7,len(cluster))/3,delta(pitches),(max(pitches,default=p)-p)/24,
            delta(cluster),(max(cluster,default=p)-p)/24,
            min([end-n[0] for n in local]+[60])/50,
            sum(n[2]==p for n in local)/3,sum(n[2]<50 for n in nearby)/3,
            sum(n[0]+n[1]==end for n in local)/4]


def build():
    data=defaultdict(list)
    for row in read_corpus():
        if row["source"]=="performance":
            data[int(row["song"][1:])].append(row)
    train=defaultdict(lambda:([],[]))
    with zipfile.ZipFile(MAESTRO) as z:
        meta=csv.DictReader(z.read("maestro-v3.0.0/maestro-v3.0.0.csv").decode("utf-8-sig").splitlines())
        for i,m in enumerate(meta):
            if i not in data:continue
            score=Score.from_midi(z.read("maestro-v3.0.0/"+m["midi_filename"]),ttype="second")
            first=round(min(n.time for track in score.tracks for n in track.notes
                            if 21<=n.pitch<=108 and n.duration>=.02)*100)
            pedals=sorted((round(q.time*100)-first,round((q.time+q.duration)*100)-first)
                          for track in score.tracks for q in track.pedals)
            if not pedals:continue
            starts=[k[0] for k in pedals]
            all_notes=as_notes(score)
            for row in data[i]:
                x,y=train[row["split"]]
                notes=row["response"]
                idx=int(row["id"].split("_")[1])
                offset=all_notes[idx][0]
                for j,n in enumerate(notes):
                    t,d,p,v=n
                    at=offset+t+d
                    if all_notes[idx+j][1]!=d:continue  # artificial cut at the sample boundary
                    assert all_notes[idx+j][0]==offset+t and all_notes[idx+j][2:]==[p,v]
                    k=bisect.bisect_right(starts,at)-1
                    tail=max(0,min(MAX_TICKS,pedals[k][1]-at)) if k>=0 else 0
                    if tail:
                        for u,_,q,_ in notes[j+1:]:
                            if u>=t+d+tail:break
                            if q==p:tail=max(0,u-t-d);break
                    x.append(features(n,notes))
                    y.append(tail/MAX_TICKS)
            if i%250==0:print("Processed",i,flush=True)
    return {name:(torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32))
            for name,(x,y) in train.items()}


def train():
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    assert checksum(MAESTRO)==CHECKSUMS[MAESTRO]
    parts=build()
    X,Y=parts["train"]
    mean=Y.mean()
    print("Notes",len(Y),"mean",float(mean*MAX_TICKS),flush=True)
    net=nn.Sequential(nn.Linear(X.shape[1],32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1),nn.Sigmoid())
    opt=torch.optim.AdamW(net.parameters(),lr=.005)
    def evaluate(m,split):
        x,y=parts[split]
        with torch.no_grad():
            z=m(x).flatten()
            def rms(a):return float(torch.sqrt(((a-y)**2).mean())*MAX_TICKS*10)
            return dict(n=len(y),baseline_zero_ms=rms(0),constant_ms=rms(mean),learned_ms=rms(z),
                        correlation=float(torch.corrcoef(torch.stack([z,y]))[0,1]),avg_ms=float(z.mean()*MAX_TICKS*10))
    best_loss=math.inf
    for epoch in range(22):
        if epoch==15:opt.param_groups[0]["lr"]=.001
        for idx in torch.randperm(len(X)).split(2048):
            loss=((net(X[idx]).flatten()-Y[idx])**2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        dev=evaluate(net,"valid")
        if dev["learned_ms"]<best_loss:
            best=copy.deepcopy(net)
            best_epoch=epoch+1
            best_loss=dev["learned_ms"]
    layers=[dict(weight=layer.weight.tolist(),bias=layer.bias.tolist()) for layer in best if isinstance(layer,nn.Linear)]
    OUT.mkdir(exist_ok=True)
    (OUT/"pedal.json").write_text(json.dumps(layers,separators=(",",":")))
    report=dict(train_notes=len(Y),seed=SEED,max_ms=MAX_TICKS*10,mean_ms=float(mean*MAX_TICKS*10),
                epoch=best_epoch,dev=evaluate(best,"valid"),test=evaluate(best,"test"))
    e.dump(OUT/"evaluation.json",report)
    print(report,flush=True)

if __name__=="__main__":
    train()
