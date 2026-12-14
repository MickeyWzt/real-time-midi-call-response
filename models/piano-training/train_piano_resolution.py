"""Continue the timing adapter on long answers. Prefer observed late pitches
to locally plausible alternatives. No manual chord labels or inference rules."""
import math, time, random
from collections import Counter
from train_piano_timing import as_prompt
from train_piano_response import (torch,F,e,SEED,checksum,RUN,read_corpus,load_adapter,training_pairs,
                                  encoded,holdout,summary,criterion,evaluate)
from piano_corpus import span

INITIAL=RUN/'timing/step-280'
DEST=RUN/'resolution'
SEED9=SEED+19

def objective(model,batch):
    width=max(len(t) for t,_ in batch)
    ids=torch.zeros(len(batch),width,dtype=torch.long)
    mask=torch.zeros_like(ids,dtype=torch.bool)
    for i,(t,start) in enumerate(batch):
        ids[i,:len(t)]=torch.tensor(t)
        mask[i,start:len(t)]=True
    ids,mask=ids.to(model.device),mask[:,1:].to(model.device)
    targets=ids[:,1:][mask]
    base=model.get_base_model()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        hidden=base.transformer(input_ids=ids[:,:-1],use_cache=False).last_hidden_state
        logits=base.get_output_embeddings()(hidden[mask]).float()
    loss=F.cross_entropy(logits,targets,reduction='none').reshape(-1,3)
    pitches=targets[2::3]
    # Contrast alternatives in adjacent keys and scale steps at the same
    # register. Back off when the real note is already much more likely.
    rivals=pitches[:,None]+pitches.new_tensor([-5,-3,-2,-1,1,2,3,5])
    scores=logits[2::3]
    true=scores.gather(1,pitches[:,None])
    ranking=F.softplus(scores.gather(1,rivals)-true+.4).mean(1)
    pieces=[]
    for l,r in zip(loss.split([(len(t)-i)//3 for t,i in batch]),ranking.split([(len(t)-i)//3 for t,i in batch])):
        late=len(l)*3//5
        pieces.append(l.mean()+.27*l[late:,2].mean()+.18*r[late:].mean())
    return torch.stack(pieces).mean()

def evaluate_end(result,corpus,model):
    with torch.inference_mode():
        from train_piano_response import loss_by_token
        groups=[]
        for source in ('crd','performance'):
            cases=[r for r in corpus[source] if span(r['response'])>=350 and len(r['response'])>=16]
            total=0
            parts=[]
            for i in range(0,len(cases),2):
                subset=cases[i:i+2]
                res=loss_by_token(model,[encoded(r) for r in subset])
                for l in res.split([len(r['response']) for r in subset]):
                    v=l[len(l)*3//5:,2]
                    parts.append(v.sum())
                    total+=len(v)
            groups.append(float(sum(parts)/total))
        result['late_pitch_nll']=groups

def main():
    if DEST.exists(): raise FileExistsError(DEST)
    assert checksum(INITIAL/'adapter_model.safetensors')=='56e41471690fbdec937197ffe246fc87ddfe5e83ee743ad5187c7b9e38579a1e'
    rng=random.Random(SEED9)
    torch.manual_seed(SEED9)
    torch.set_num_threads(2)
    data=read_corpus()
    valid=holdout(data,'valid')
    rehearsal=training_pairs(data,rng)
    source=[r for r in data if r["split"]=="train" and min(len(r["call"]),len(r["response"]))>=14
            and max(len(r["call"]),len(r["response"]))<=70 and 350<=span(r["response"])<=820]
    items=[]
    for k,number in [('crd',650),('performance',810)]:
        pool=[r for r in source if r['source']==k]
        items+=rng.sample(pool,min(number,len(pool)))
    items+=rehearsal[:580]
    rng.shuffle(items)
    cases=[encoded(as_prompt(r,rng) if rng.random()<.32 else r,rng) for r in items]
    batches=[cases[i:i+3] for i in range(0,len(items),3)]
    print(Counter(r["source"] for r in items),len(batches),flush=True)
    model=load_adapter(INITIAL,True)
    model.eval()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=2e-5,fused=True)
    stats={}
    start=time.perf_counter()
    def measure(step):
        full=evaluate(model,valid)
        stats[step]=dict(valid=summary(full),score=criterion(full))
        evaluate_end(stats[step],valid,model)
        print(step,stats[step],flush=True)
        if step:model.save_pretrained(DEST/f"step-{step}",save_embedding_layers=False)
        e.dump(DEST/'training.json',dict(seed=SEED9,history=stats,examples=len(items),elapsed=time.perf_counter()-start,
            sources=Counter(r["source"] for r in items),base=checksum(INITIAL/'adapter_model.safetensors')))
    measure(0)
    for i,batch in enumerate(batches,1):
        opt.param_groups[0]["lr"]=2.7e-5*min(1,i/42)*(.6+.4*math.cos(math.pi*i/len(batches)))
        opt.zero_grad(set_to_none=True)
        objective(model,batch).backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if i%100==0:print(i,round(time.perf_counter()-start,1),flush=True)
        if i in (len(batches)//2,len(batches)):measure(i)

if __name__=='__main__':main()
