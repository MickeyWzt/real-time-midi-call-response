"""Optional loopback-only AMT forward pass. The browser retains the decoder."""
from __future__ import annotations
import hashlib
from pathlib import Path
import subprocess
from threading import Lock
import time

BASE = "45af5006d529a19af3654c729192c072f3aeb9e7e13e9eaf92c19bfd7c87e4d8"
ADAPTERS = (
    ("jazz","85eebe6d4b51743c6c9338feeefdee6668712c5af8df93b89531fef5a8817f6f"),
    ("crd","56e41471690fbdec937197ffe246fc87ddfe5e83ee743ad5187c7b9e38579a1e"),
    ("long","cc9adcd398ee6a6b2f0d85b82c16bb7c8dd76029adcc258eed7fea14decc8ec5"),
)
LIVE_ADAPTERS = (
    ("peer","91967922e7bce837ac92d6d27d59eb8e389ee83c443cfa29e3b47bbd54ca9428"),
    ("peer-long","140e621e8b3c8b2f175863b4e2c5a851a669bd17171c77b79398cc66aafc3f40"),
)
REST = 11000 + 129*128
SLOTS = ((0,10000), (10000,11000), (11000,REST))


def available():
    """Skip CUDA startup before importing torch on a busy or small device."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.free", "--format=csv,noheader,nounits", "--id=0"],
            capture_output=True, timeout=2, check=True, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        load,free = map(int,result.stdout.strip().split(","))
        return load < 70 and free >= 2048
    except (ValueError,OSError,subprocess.SubprocessError):
        return False


def create(project: Path, verified_model: Path, digest: str, *, live=False):
    """Use the launcher's hash-verified checkpoint and pinned release adapters."""
    if digest != BASE or not available():
        return None
    paths = []
    for folder,expected in ADAPTERS + (LIVE_ADAPTERS if live else ()):
        path = Path(__file__).resolve().parents[1]/'adapters'/folder/'adapter_model.safetensors'
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            return None
        paths.append(path)
    import torch
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 1400 * 1024**2:
        return None
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    with torch.inference_mode():
        weights=torch.load(verified_model, map_location='cpu', weights_only=True, mmap=True)
        model=PianoForward(torch, weights, [load_file(str(p)) for p in paths])
        # Exercise the real kernels, not just device discovery.
        model.predict(2,[55026,0,10025,11060,37],True)
        model.predict(2,[55026,0,10025,11060,37,10025],False)
        return model


class PianoForward:
    """One serialized KV state. Only an exact matching token prefix can be reused."""
    def __init__(self,torch,weights,adapters):
        self.torch=torch
        self.lock=Lock()
        self.weights={k:v.to(device='cuda') for k,v in weights.items() if v is not None}
        self.wte=self.weights['wte.weight']
        self.layers=[]
        self.cache=[]
        for i in range(12):
            prefix=f'h.{i}.'
            layer={k[len(prefix):]:v for k,v in self.weights.items() if k.startswith(prefix)}
            projection=layer['attn.c_attn.weight']
            matrices=[projection]
            for adapter in adapters:
                label=f'base_model.model.transformer.h.{i}.attn.c_attn.lora_'
                a,b=[adapter[label+side+'.weight'].cuda() for side in ('A','B')]
                matrices.append(torch.addmm(projection,a.T,b.T,alpha=2.))
            self.layers.append((layer,matrices))
            self.cache.append(torch.empty((2,12,1024,64),device='cuda'))
        self.positions=torch.arange(1024,device='cuda')
        self.prefix=[]
        self.variant=-1
        self.variant_count=1+len(adapters)
        self.slow=0

    def predict(self,variant,tokens,reset):
        if not 0<=variant<self.variant_count or not 1<=len(tokens)<=1024 or tokens[0]!=55026 or min(tokens)<0 or max(tokens)>=55028:
            raise ValueError("Invalid token sequence")
        t=self.torch
        with self.lock,t.inference_mode():
            if reset and (self.slow >= 3 or t.cuda.mem_get_info()[0] < 960*1024**2):
                raise RuntimeError("Device busy")
            then=time.monotonic()
            start=0
            if not reset and variant==self.variant:
                # Always recompute the final token on a rewind.
                for a,b in zip(self.prefix,tokens[:-1]):
                    if a!=b:break
                    start+=1
            self.prefix=[]
            stop=len(tokens)
            pos=self.positions[start:stop]
            idx=t.tensor(tokens[start:],dtype=t.long,device='cuda')
            x=self.wte[idx]+self.weights['wpe.weight'][pos]
            f=t.nn.functional
            mask=None if start+1==stop else self.positions[:stop][None,:]<=pos[:,None]
            for layer,((w,matrices),kv) in enumerate(zip(self.layers,self.cache),1):
                y=f.layer_norm(x,(768,),w['ln_1.weight'],w['ln_1.bias'])
                qkv=t.addmm(w['attn.c_attn.bias'],y,matrices[variant])
                q,k,v=qkv.view(stop-start,3,12,64).permute(1,2,0,3).unbind()
                kv[0,:,start:stop].copy_(k)
                kv[1,:,start:stop].copy_(v)
                # music-small enables scale_attn_by_inverse_layer_idx.
                a=f.scaled_dot_product_attention(q,kv[0,:,:stop],kv[1,:,:stop],attn_mask=mask,scale=.125/layer)
                h=a.transpose(0,1).reshape(stop-start,768)
                x=x+t.addmm(w['attn.c_proj.bias'],h,w['attn.c_proj.weight'])
                y=f.layer_norm(x,(768,),w['ln_2.weight'],w['ln_2.bias'])
                h=f.gelu(t.addmm(w['mlp.c_fc.bias'],y,w['mlp.c_fc.weight']),approximate='tanh')
                x=x+t.addmm(w['mlp.c_proj.bias'],h,w['mlp.c_proj.weight'])
            y=f.layer_norm(x[-1],(768,),self.weights['ln_f.weight'],self.weights['ln_f.bias'])
            slot=(stop-1)%3
            lo,hi=SLOTS[slot]
            if slot==2 and variant:
                lo=11000+128*int(variant>=2)
                hi=lo+128
            result=t.cat((self.wte[lo:hi].mv(y),self.wte[REST:REST+1].mv(y))).cpu().numpy()
            if not t.from_numpy(result).isfinite().all():
                raise RuntimeError("Invalid logits")
            self.prefix=tokens
            self.variant=variant
            if not reset:
                self.slow=max(0,self.slow+(1 if time.monotonic()-then>.075 else -1))
            return result.tobytes()
