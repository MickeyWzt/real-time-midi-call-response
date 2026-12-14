"""Estimate touch after a 50 ms attack group closes, before playing it."""
import copy, json, math, random
from piano_touch import (torch, nn, features, read_corpus, SEED, RUN, DATA, checksum, span, assess, e)
OUT = RUN / 'voicing'
SEED9=SEED+31

def chords(call,reply):
    # Use the currently buffered attack, its next onset time, and past events.
    # The pitch and velocity of the following group are invisible.
    length=span(call)
    level=sum(v for *_,v in call)/len(call)
    start=0
    while start<len(reply):
        end=start+1
        while end<len(reply) and reply[end][0]-reply[start][0]<=5:
            end+=1
        group=reply[start:end]
        pitches=[n[2] for n in group]
        low, high=min(pitches),max(pitches)
        ref=reply[start][0]
        gap=reply[end][0]-ref if end<len(reply) else 90
        prior=[n[2] for n in reply[:start] if n[0]>=ref-110]
        near=[n[3] for n in call if abs(n[0]-ref)<=40]
        for t,d,p,_ in group:
            echo=[n[3] for n in call if abs(n[0]-t)<=6 and abs(n[2]-p)<=1]
            yield [min(8,len(group))/4,int(p==high),int(p==low),(p-low)/20,(high-p)/20,
                   (p-sum(pitches)/len(pitches))/16, (t-ref)/5,min(gap/60,2),math.log1p(gap)/4,
                   min(d/max(1,gap),2),min(2,d/max(n[1] for n in group)),int(end==len(reply)),
                   (p-max(prior,default=p))/16,(p-min(prior,default=p))/16,
                   min(1,max(-1,(length-t)/100)),int(bool(echo)),
                   (sum(echo)/len(echo)-level)/16 if echo else 0,
                   (sum(near)/len(near)-level)/16 if near else 0]
        start=end

def make(rows):
    xs=[];targets=[];base=[];groups=[]
    for r in rows:
        call,resp=r['call'],r['response']
        i=len(xs)
        for (x,m),z,note in zip(features(call,resp),chords(call,resp),resp,strict=True):
            xs.append(x+z);targets.append(note[3]);base.append(m)
        groups.append((i,len(xs)))
    return torch.tensor(xs,dtype=torch.float32),torch.tensor(targets,dtype=torch.float32),torch.tensor(base),groups

def train():
    if OUT.exists():raise FileExistsError(OUT)
    torch.manual_seed(SEED9)
    torch.set_num_threads(3)
    rows=read_corpus()
    train=[r for r in rows if r['split']=='train' and r['source'] in ('performance','crd','line')]
    random.Random(SEED9).shuffle(train)
    X,Y,base,groups=make(train)
    valid=make([r for r in rows if r['split']=='valid' and r['source'] in ('performance','crd')])
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print('Training',device,len(train),len(X),X.shape[1],flush=True)
    x=X.to(device)
    y=((Y-base)/16).to(device)
    # Pad only the phrase index, never use padding in loss or statistics.
    indices=nn.utils.rnn.pad_sequence([torch.arange(a,b) for a,b in groups],batch_first=True,padding_value=-1).to(device)
    net=nn.Sequential(nn.Linear(X.shape[1],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    best=None
    history=[]
    for epoch in range(26):
        if epoch==17:opt.param_groups[0]['lr']=.001
        for batch in torch.randperm(len(groups),device=device).split(96):
            idx=indices[batch]
            mask=(idx>=0).float()
            def avg(v):return (v*mask).sum(1)/mask.sum(1)
            def centered(v):return v-avg(v)[:,None]
            def std(c):return (avg(c.square())+.0001).sqrt()
            pred=net(x[idx]).squeeze(-1)
            target=y[idx]
            cp,ct=centered(pred),centered(target)
            error=nn.functional.smooth_l1_loss(pred,target,beta=.55,reduction='none')
            # Optimize within-phrase contour and dynamics as well as absolute accuracy.
            shape=avg(cp*ct)/(std(cp)*std(ct))
            loss=(avg(error)-.22*shape+.36*(std(cp)-std(ct)).square()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        cpu=copy.deepcopy(net).cpu()
        scores=assess(cpu,valid)
        history.append(scores)
        objective=scores['learned_mae']-5*scores['within_phrase_correlation']+.09*abs(scores['reference_centered_std']-scores['centered_std'])
        if best is None or objective<best[0]:best=(objective,epoch+1,cpu)
        if epoch%5==0:print(epoch,scores,flush=True)
    model=best[-1]
    exported=[dict(weight=l.weight.tolist(),bias=l.bias.tolist()) for l in model if isinstance(l,nn.Linear)]
    OUT.mkdir(parents=True)
    (OUT/'voicing.json').write_text(json.dumps(exported,separators=(',',':')))
    result={}
    for src in ('performance','crd','line','piano'):
        test=[r for r in rows if r['split']=='test' and r['source']==src]
        result[src]=assess(model,make(test))
        print('test',src,result[src],flush=True)
    e.dump(OUT/'evaluation.json',dict(train_pairs=len(groups),train_notes=len(x),dev=history,epoch=best[1],
          test=result,seed=SEED9,corpus=checksum(DATA/'pairs.jsonl')))
if __name__=='__main__':train()
