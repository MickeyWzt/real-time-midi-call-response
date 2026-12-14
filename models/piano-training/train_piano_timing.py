"""Robustness pass on training pairs only. Keep small timing errors in the prompt."""
import train_piano_dialogue as rank
from train_piano_dialogue import base, torch, e, SEED, RUN, F, read_corpus, checksum
import random, math, time
from collections import Counter

START=RUN/"dialogue/step-416"
DEST=RUN/"timing"
def as_prompt(row,rng):
    # Simulate staggered fingers on each attacked chord and different releases.
    notes=[]
    for t,d,p,v in row["call"]:
        notes.append([max(0,t+rng.choice([-3,-2,-1,-1,0,0,0,0,1,1,2,3])),max(3,d+rng.randint(-4,4)),p,v])
    notes.sort(key=lambda z:(z[0],z[2]))
    next_hit={}
    kept=[]
    for t,d,p,v in reversed(notes):
        if p in next_hit:
            d=min(d,next_hit[p]-t-1)
        if d<=0:continue
        next_hit[p]=t
        kept.append([t,d,p,v])
    kept.reverse()
    origin=kept[0][0]
    for n in kept:n[0]-=origin
    return dict(row,call=kept)

def train():
    if (DEST/"training.json").exists():raise FileExistsError(DEST)
    DEST.mkdir(exist_ok=True)
    assert checksum(START/"adapter_model.safetensors") == "0bb0c6ca98555c514f12511339db393685017839a6746a0424796b5e96d50d28"
    torch.set_num_threads(4)
    torch.manual_seed(SEED+12)
    rng=random.Random(SEED+12)
    corpus=read_corpus()
    valid=base.holdout(corpus,"valid")
    perturbed={k:[as_prompt(r,rng) for r in group] for k,group in valid.items()}
    jitter=[as_prompt(r,rng) for r in corpus if r["split"]=="train"]
    rng.shuffle(jitter)
    mix=rank.pairs(jitter)[:1120]
    batches=[mix[i:i+2] for i in range(0,len(mix),2)]
    # Rehearse ordinary accompaniment and single-key rhythm alongside preferences.
    rehearsal=[r for r in base.training_pairs(corpus,rng)
               if r["source"] in ("piano","rhythm","line") and len(r["response"])<65]
    rehearsal=[base.encoded(r,rng) for r in rehearsal[:len(batches)]]
    model=base.load_adapter(START,True)
    model.eval()
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=2e-5,fused=True)
    t=time.perf_counter()
    history={}
    def measure(i):
        r=base.evaluate(model,valid)
        q=base.evaluate(model,perturbed)
        history[i]={"valid":base.summary(r),"jitter":base.summary(q),"score":(base.criterion(r)+base.criterion(q))/2}
        print("Step",i,history[i],flush=True)
        e.dump(DEST/f"valid-{i}.json",dict(clean=r,staggered=q))
        if i:model.save_pretrained(DEST/f"step-{i}",save_embedding_layers=False)
    measure(0)
    with torch.no_grad():refs=[rank.score(model,b)[0].detach() for b in batches]
    for i,b in enumerate(batches):
        lr=2.2e-5*min(1.,(i+1)/32)*(.6+.4*math.cos(math.pi*i/len(batches)))
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        margin,nll=rank.score(model,b)
        loss=nll+.16*F.softplus(-3*(margin-refs[i])).mean()
        loss.backward()
        clean=base.loss_by_token(model,[rehearsal[i]]).mean()
        (.25*clean).backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if (i+1)%100==0:print(i+1,"/",len(batches),round(time.perf_counter()-t,1),flush=True)
        if i+1 in (len(batches)//2,len(batches)):measure(i+1)
    e.dump(DEST/'training.json',dict(seed=SEED+12,dev=history,steps=len(batches),sources=Counter(r[0] for r in mix),
           rehearsal=len(rehearsal),seconds=time.perf_counter()-t,prior=checksum(START/'adapter_model.safetensors')))
if __name__=="__main__":train()
