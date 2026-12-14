"""Rehearse live two-hand exchanges after long-phrase tuning; compare against
an unchanged answer using matched upper voices. Synthetic labels only."""
import time, math, random
from collections import Counter
import train_piano_dialogue as rank
from train_piano_timing import as_prompt
from train_piano_resolution import evaluate_end
from train_piano_response import torch, F, e, SEED, checksum, RUN, read_corpus, load_adapter, holdout, summary, evaluate, criterion

START=RUN/'resolution/step-340'
DEST=RUN/'exchange'
def main():
    if DEST.exists():raise FileExistsError(DEST)
    assert checksum(START/'adapter_model.safetensors')=='9d502ec027f4f076291658dae9dac3db8a21a066718b244c2aa9c4d88372473f'
    seed=SEED+41
    rng=random.Random(seed)
    torch.set_num_threads(2);torch.manual_seed(seed)
    corpus=read_corpus()
    valid=holdout(corpus,'valid')
    items=rank.pairs([as_prompt(r,rng) if rng.random()<.44 else r for r in corpus if r['split']=='train'])
    items=items[:1280]
    batches=[items[i:i+2] for i in range(0,len(items),2)]
    model=load_adapter(START,True)
    model.eval()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=2e-5,fused=True)
    print(Counter(x[0] for x in items),len(batches),flush=True)
    start=time.perf_counter()
    with torch.no_grad():ref=[rank.score(model,b)[0].detach() for b in batches]
    stats={}
    for i,batch in enumerate(batches):
        opt.param_groups[0]['lr']=2.2e-5*min(1,(i+1)/28)*(.7+.3*math.cos(math.pi*i/len(batches)))
        opt.zero_grad(set_to_none=True)
        metric,nll=rank.score(model,batch)
        loss=nll+.20*F.softplus(-3*(metric-ref[i])).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%100==0:print(i+1,time.perf_counter()-start,flush=True)
        if i+1 in [len(batches)//2,len(batches)]:
            scores=evaluate(model,valid)
            info=dict(valid=summary(scores),score=criterion(scores))
            evaluate_end(info,valid,model)
            stats[i+1]=info
            model.save_pretrained(DEST/f'step-{i+1}',save_embedding_layers=False)
            print(i+1,info,flush=True)
            e.dump(DEST/'training.json',dict(history=stats,seed=seed,base=checksum(START/'adapter_model.safetensors'),
                seconds=time.perf_counter()-start,synthetic_preferences=Counter(x[0] for x in items)))
if __name__=='__main__':main()
