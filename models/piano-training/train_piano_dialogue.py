"""Prefer real responses over unchanged echoes. These are synthetic preferences, not listener ratings."""
import random
import json
import math
import statistics
import time
from collections import Counter
import train_piano_response as base
from train_piano_response import torch, F, e, RUN, SEED, read_corpus, checksum

PREVIOUS = RUN / "step-1527"
TARGET = RUN / "dialogue"


def pairs(rows):
    # Contrast only the melodic attacks after a short establishing motif.
    # A shared bass line or a repeated inner voice is not a negative label.
    rng = random.Random(SEED + 1)
    out = []
    for source, limit in [("crd",1152), ("performance",384), ("line",128)]:
        subset = [r for r in rows if r["source"] == source and r["split"] == "train"
                  and 10 <= min(len(r["call"]), len(r["response"]))
                  and max(len(r["call"]), len(r["response"])) <= 65]
        rng.shuffle(subset)
        added = 0
        for row in subset:
            def top(notes):
                middle = statistics.median(n[2] for n in notes)
                return [i for i,(t,d,p,v) in enumerate(notes) if (source=="line" or p >= middle)
                        and not any(ot <= t+4 and op>p for ot,_,op,_ in notes[i+1:i+7])]
            a,b = [top(row[part]) for part in ("call","response")]
            n = min(len(a),len(b),18)
            if n < 7 or len(set(row["call"][i][2] for i in a)) < 4:
                continue
            if sum(row["call"][i][2]!=row["response"][j][2] for i,j in zip(a[:n],b[:n])) < n*.45:
                continue
            # Both alternatives share the exact same transposed and stretched prompt.
            pos, start = base.encoded(row,rng)
            neg = pos[:start]
            boundary = max(t + d - 10000 for t,d in zip(pos[1:start:3],pos[2:start:3])) + 12
            for i in range(1,start,3):
                neg.extend([pos[i]+boundary,pos[i+1],pos[i+2]+128])
            out.append((source,row["id"], [(pos,start),(neg,start)], [b[2:n],a[2:n]]))
            added += 1
            if added >= limit:
                break
    rng.shuffle(out)
    return out


def score(model,batch):
    examples=[pair for _,_,sides,_ in batch for pair in sides]
    values=base.loss_by_token(model,examples)
    parts=values.split([(len(tok)-cut)//3 for tok,cut in examples])
    losses=torch.stack([part[idx,2].mean() for part,idx in zip(parts,[x for *_,masks in batch for x in masks])])
    return losses[1::2]-losses[::2], torch.cat(parts[::2]).mean()


def train():
    if (TARGET/"training.json").exists():
        raise FileExistsError(TARGET)
    TARGET.mkdir(parents=True,exist_ok=True)
    assert checksum(PREVIOUS/"adapter_model.safetensors") == "a7b4b41753be17e790c7404fe2124869b46cffe20cbaf90aa93e4ef3b11f25f2"
    torch.manual_seed(SEED + 1)
    corpus=read_corpus()
    valid=base.holdout(corpus,"valid")
    mix=pairs(corpus)
    batches=[mix[i:i+2] for i in range(0,len(mix),2)]
    print("Preference mix",Counter(ex[0] for ex in mix),flush=True)
    model=base.load_adapter(PREVIOUS,True)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=2.5e-5,weight_decay=.01,fused=True)
    steps=len(batches)
    start=time.perf_counter()
    report={}
    refs=[]
    with torch.no_grad():
        model.eval()
        for i,batch in enumerate(batches):
            refs.append(score(model,batch)[0].detach())
            if i%200==0:print("Frozen reference", i, steps, flush=True)
    def save(step):
        result=base.evaluate(model,valid)
        e.dump(TARGET/f"dev-{step}.json",result)
        report[step]=dict(nll=base.summary(result), criterion=base.criterion(result))
        print("Validation",step,report[step],flush=True)
        model.save_pretrained(TARGET/f"step-{step}",save_embedding_layers=False)
    margins=[]
    for i,batch in enumerate(batches):
        # Keep dropout off to match frozen reference pairwise margins.
        lr=3.5e-5*min(1.,(i+1)/40)*(.4+.6*(1+math.cos(math.pi*i/steps))/2)
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True)
        cur,nll=score(model,batch)
        relative=cur-refs[i]
        ranking=F.softplus(-3*relative).mean()
        loss=nll+.18*ranking
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        margins.extend(relative.detach().tolist())
        if (i+1)%100==0 or i==0:
            print("Step",i+1,"margin vs anchor",round(statistics.mean(margins[-200:]),4),
                  "seconds",round(time.perf_counter()-start,1),flush=True)
        if i+1 in (steps//2,steps):save(i+1)
    e.dump(TARGET/"training.json",dict(dev=report,seed=SEED+1,steps=steps,examples=len(mix),
           reference_sha256=checksum(PREVIOUS/"adapter_model.safetensors"),
           sources=Counter(ex[0] for ex in mix),seconds=time.perf_counter()-start,
           loss="reference NLL + 0.18 softplus(-3 delta) on matched upper-voice average log-probs",
           negatives="Unchanged prompt, synthetic labels. No listener data."))
    print("Completed",steps,flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    train()
