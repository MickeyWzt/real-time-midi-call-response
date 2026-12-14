"""Continue the deployed rank-8 CRD LoRA and select on validation works only."""
import argparse
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict

import piano_run as e
from piano_corpus import DATA, RUN, HERE, SEED, read_corpus, checksum
import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM

OLD = HERE / "crd"
BATCH = 4


def training_pairs(corpus, rng):
    by_source = defaultdict(list)
    for row in corpus:
        if row["split"] == "train":
            by_source[row["source"]].append(row)
    pairs = [x for key in ("crd", "piano", "line") for x in by_source[key]]
    pairs.extend(rng.sample(by_source["performance"], 1800))
    # Transfer the rhythm of annotated exchanges onto one key. The pitches
    # are ablated here, not transcribed as single-key human performances.
    for row in rng.sample(by_source["line"], 360):
        pitch = rng.randint(46, 78)
        item = dict(row, source="rhythm")
        for side in ("call", "response"):
            notes = row[side]
            item[side] = [[t, min(d, max(2, notes[i+1][0]-t-2)) if i+1<len(notes) else d, pitch, v]
                          for i, (t,d,_,v) in enumerate(notes)]
        pairs.append(item)
    rng.shuffle(pairs)
    return pairs


def encoded(row, rng=None):
    pitch_delta, stretch = 0, 1.0
    if rng and rng.random() < .6:
        pitches = [n[2] for side in ("call","response") for n in row[side]]
        pitch_delta = rng.randint(max(-5, 21-min(pitches)), min(5, 108-max(pitches)))
        stretch = rng.choice([.90, .96, 1.0, 1.05, 1.12])
    def scale(notes):
        return [(round(t*stretch), min(999,max(1,round(d*stretch))), p+pitch_delta) for t,d,p,_ in notes]
    call = scale(row["call"])
    response = scale(row["response"])
    boundary = max(t+d for t,d,p in call) + 12
    sequence = [55026]
    for t,d,p in call:
        sequence.extend([t,10000+d,11000+p])
    first_target = len(sequence)
    for t,d,p in response:
        sequence.extend([t+boundary,10000+d,11128+p])
    assert len(sequence) <= 1024 and sequence[-3] < 10000
    return sequence, first_target


def loss_by_token(model, examples):
    # Right padding is never visible to earlier tokens in causal attention.
    width = max(len(ids) for ids, _ in examples)
    tokens = torch.zeros((len(examples), width), dtype=torch.long)
    keep = torch.zeros_like(tokens, dtype=torch.bool)
    for i,(ids, start) in enumerate(examples):
        tokens[i,:len(ids)] = torch.tensor(ids)
        keep[i,start:len(ids)] = True
    tokens = tokens.to(model.device)
    targets = keep[:,1:].to(model.device)
    backbone = model.get_base_model()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = backbone.transformer(input_ids=tokens[:,:-1], use_cache=False).last_hidden_state
        logits = backbone.get_output_embeddings()(out[targets])
        loss = F.cross_entropy(logits.float(), tokens[:,1:][targets], reduction="none")
    return loss.reshape(-1,3)


@torch.no_grad()
def evaluate(model, cases):
    model.eval()
    report = {}
    for source, subset in cases.items():
        rows = []
        for i in range(0,len(subset),2):
            selected = subset[i:i+2]
            examples = [encoded(r) for r in selected]
            result = loss_by_token(model, examples)
            for case, values in zip(selected, result.split([len(r["response"]) for r in selected])):
                rows.append(dict(id=case["id"], n=len(values), sums=values.sum(0).tolist()))
        total = sum(r["n"] for r in rows)
        means = [sum(r["sums"][i] for r in rows)/total for i in range(3)]
        report[source] = dict(nll=sum(means)/3, means=means, by_pair=rows)
    return report


def holdout(corpus, split):
    result = {}
    for name in ("crd","line","piano","performance"):
        candidates = [r for r in corpus if r["source"]==name and r["split"]==split]
        if name == "performance":
            distinct = {}
            for row in candidates:
                distinct.setdefault(row["song"], row)
            candidates = list(distinct.values())
        result[name] = candidates
    return result


def summary(report):
    return {k:round(v["nll"],5) for k,v in report.items()}


def criterion(report):
    weights = {"crd":.5,"piano":.15,"line":.15,"performance":.2}
    return sum(weight*report[name]["nll"] for name,weight in weights.items())


def load_adapter(adapter, train=False):
    model = AutoModelForCausalLM.from_pretrained(str(e.MODEL),local_files_only=True,
                                               attn_implementation="sdpa",dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=train).to("cuda")
    return model


def training():
    if (RUN/"training.json").exists():
        raise FileExistsError("Finished run already present")
    RUN.mkdir(parents=True,exist_ok=True)
    assert checksum(OLD/"adapter_model.safetensors") == "59ae80be4a9af1cd7a671cf603f5e4c33a90039da0b6d2ddae1797112c924014"
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    corpus = read_corpus()
    items = training_pairs(corpus, rng)
    valid = holdout(corpus, "valid")
    encoded_pairs = [encoded(row,rng) for row in items]
    print("Training mix", Counter(r["source"] for r in items),flush=True)
    model = load_adapter(OLD, True)
    params = [p for p in model.parameters() if p.requires_grad]
    assert len(params) == 24
    before = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=.0001, weight_decay=.01, fused=True)
    steps = math.ceil(len(items)/BATCH)
    report = {}
    start = time.perf_counter()
    def measure(step):
        result = evaluate(model, valid)
        e.dump(RUN/f"dev-{step}.json",result)
        report[step] = dict(nll=summary(result), criterion=criterion(result))
        print("Validation", step, report[step],flush=True)
        if step:
            model.save_pretrained(RUN/f"step-{step}",save_embedding_layers=False)
        model.train()
    measure(0)
    accumulated = []
    for k in range(steps):
        lr = 9e-5 * min(1.,(k+1)/50) * (.3+.7*(1+math.cos(math.pi*k/steps))/2)
        optimizer.param_groups[0]["lr"]=lr
        batch = encoded_pairs[k*BATCH:(k+1)*BATCH]
        optimizer.zero_grad(set_to_none=True)
        # Limit memory on 6 GiB GPUs for the longest unrolled phrases.
        total = sum(len(ids)-cut for ids,cut in batch)
        micro = 2 if max(len(ids) for ids,_ in batch)>475 else BATCH
        loss_value = 0
        for i in range(0,len(batch),micro):
            loss = loss_by_token(model,batch[i:i+micro]).sum()/total
            loss.backward()
            loss_value += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        accumulated.append(loss_value)
        if (k+1)%100 == 0 or k in (0,9,29):
            print(f"Step {k+1}/{steps} NLL {statistics.mean(accumulated[-100:]):.4f}, "
                  f"{time.perf_counter()-start:.1f}s, peak {torch.cuda.max_memory_allocated()/2**20:.0f} MiB", flush=True)
        if k+1 in (400,900,steps):
            measure(k+1)
    best = min(report,key=lambda i:report[i]["criterion"])
    e.dump(RUN/"training.json",dict(seed=SEED, corpus_sha256=checksum(DATA/"pairs.jsonl"),
           mix=Counter(r["source"] for r in items),prior=checksum(OLD/"adapter_model.safetensors"),
           base_sha256=checksum(e.MODEL/"pytorch_model.bin"), batch=BATCH,steps=steps,
           parameters=sum(p.numel() for p in params), changed=sum(not torch.equal(a,b) for a,b in zip(before,params)),
           dev=report, best=best,seconds=time.perf_counter()-start, device=torch.cuda.get_device_name()))
    print("Selected on validation:",best,flush=True)


def test():
    selected=json.loads((RUN/"training.json").read_bytes())["best"]
    test_rows=holdout(read_corpus(),"test")
    model=load_adapter(OLD)
    model.load_adapter(str(RUN/f"step-{selected}"),adapter_name="candidate")
    for name in ("default","candidate"):
        model.set_adapter(name)
        result = evaluate(model,test_rows)
        e.dump(RUN/f"test-{name}.json",result)
        print(name,summary(result),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["train","test"])
    torch.set_num_threads(4)
    if p.parse_args().stage=="train":
        training()
    else:
        test()
