"""Estimate how long to leave for a continuation after the last key lifts.
Targets are internal rests in adjacent performed and annotated phrase examples.
End labels are segmentation proxies, not annotations of human intent."""
import json, math, statistics
import piano_run as e
from piano_corpus import read_corpus,SEED,RUN,DATA,checksum
import torch
from torch import nn

def samples(r):
    notes=sorted(r['call'])
    onsets=[]; rests=[]; last=0; lengths=[];keys=set();arcs=[]
    for i,(t,d,p,v) in enumerate(notes):
        if not onsets or t-onsets[-1]>8:onsets.append(t)
        if t>last:rests.append(t-last)
        lengths.append(d)
        last=max(last,t+d)
        keys.add(p)
        if i==0:continue
        final=i+1==len(notes)
        gap=0 if final else notes[i+1][0]-last
        if not final and gap<=0:continue
        window=onsets[-8:]
        iois=[b-a for a,b in zip(window,window[1:])]
        rate=(sum(iois)/len(iois)) if iois else 100
        cutoff=max(45,min(140,math.log(20)*rate))
        old=max(cutoff-last+t,0)+15
        peak=max(rests,default=0)
        floor=56 if len(keys)==1 else (42 if i<2 else 27)
        simple=min(110,max(floor,peak*1.22+7.5,.51*cutoff-.42*(last-t)))
        feats=[cutoff/100,min(1.5,(last-t)/100),min(2,peak/60),min(1.5,len(onsets)/10),
               min(1.5,(i+1)/24),min(2,last/300),min(2,len(keys)/10),min(2,(max(keys)-min(keys))/22),
               min(2,(iois[-1] if iois else 60)/60),min(2,max(iois,default=60)/60),min(2,(rests[-1] if rests else 0)/60),
               min(2,sum(lengths[-6:])/min(6,len(lengths))/40),min(2,len(rests)/6),min(2,statistics.pstdev(iois)/35 if iois else 0)]
        yield feats,final,gap/100,old/100,simple/100

def data(rows,split):
    X=[];gold=[];works=[]
    for i,r in enumerate(rows):
        if r['split']!=split:continue
        for x,f,g,o,s in samples(r):
            X.append(x);gold.append([f,g,o,s]);works.append((i,r['source']))
    return torch.tensor(X),torch.tensor(gold),works

def report(net,batch,extra):
    x,g,works=batch
    f,gap,old,simple=g.T
    with torch.no_grad():
        raw=net(x).flatten()+extra
        pred=raw.clamp(.24,1.30)
        # Match the deployed timing limits, including single-chord/one-pitch calls.
        bound=torch.where((x[:,4]>=.4)&(x[:,2]<.52),.60,1.30)
        bound=torch.where((x[:,3]==.1)&(x[:,1]>.38)&(x[:,6]>=.3),.49,bound)
        bound=torch.where(x[:,6]==.1,(x[:,2]*.60+.12).clamp_min(.58),bound)
        live=torch.minimum(raw,bound).clamp(.26,1.30)
    ret={}
    for k in ['performance','crd','piano','line']:
        indices={i for i,s in works if s==k}
        chosen=[i for i,(_,s) in enumerate(works) if s==k]
        result={}
        for key,v in [('old',old),('learned',pred),('live',live)]:
            ids=((gap>v)&(f<.5)).nonzero().flatten().tolist()
            early={works[i][0] for i in ids}&indices
            ends=v[chosen][f[chosen]>.5]
            result[key]=[len(early),round(float(ends.median()),3)]
        ret[k]=[len(indices),result]
    return ret

def main():
    torch.manual_seed(SEED+38);torch.set_num_threads(3)
    corpus=read_corpus()
    x,p,w=data(corpus,'train')
    val=data(corpus,'valid')
    net=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for epoch in range(60):
        if epoch==40:opt.param_groups[0]['lr']=.001
        for i in torch.randperm(len(p)).split(1024):
            f,gap,old,simple=p[i].T
            y=net(x[i]).flatten()
            # Asymmetric loss. Penalize cutting into a rest much more heavily
            # than an extra 10 ms left for a potential continuation.
            tail=nn.functional.softplus(20*(gap.clamp_max(1.25)+.04-y))/20
            loss=(f*(y-.23).square()+(1-f)*(8*tail+.04*(y-old).square())).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    out=RUN/'pauses';out.mkdir(exist_ok=True)
    model=[dict(weight=l.weight.tolist(),bias=l.bias.tolist()) for l in net if isinstance(l,nn.Linear)]
    e.dump(out/'delay.json',model)
    allscores={}
    for add in [-.18,-.12,-.06,0,.06,.12]:
        v=report(net,val,add)
        print(add,v,flush=True)
        allscores[add]=v
    e.dump(out/'validation.json',dict(valid=allscores,seed=SEED+38,examples=len(x),corpus=checksum(DATA/'pairs.jsonl')))
def test_frozen():
    out=RUN/'pauses'
    net=nn.Sequential(nn.Linear(14,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
    for layer,weights in zip([l for l in net if isinstance(l,nn.Linear)],json.loads((out/'delay.json').read_bytes())):
        layer.weight.data.copy_(torch.tensor(weights['weight']))
        layer.bias.data.copy_(torch.tensor(weights['bias']))
    result=report(net,data(read_corpus(),'test'),-.06)
    e.dump(out/'deployed-test.json',result)
    print(result)

if __name__=='__main__':
    import sys
    if '--test' in sys.argv:test_frozen()
    else: main()
