"""Compare equal-weight averages on the common rank-8 training trajectory."""
import json,shutil
from train_piano_resolution import e,checksum,DEST,INITIAL,RUN
from safetensors.torch import load_file,save_file

def blend(out,parts):
    paths=[p/"adapter_model.safetensors" for p in parts]
    tensors=[load_file(str(p)) for p in paths]
    assert all(t.keys()==tensors[0].keys() for t in tensors)
    combined={key:sum(t[key] for t in tensors)/len(parts) for key in tensors[0]}
    out.mkdir(parents=True)
    shutil.copyfile(parts[0]/"adapter_config.json",out/"adapter_config.json")
    save_file(combined,str(out/'adapter_model.safetensors'),metadata={"format":"pt"})
    e.dump(out/'parents.json',{str(p.relative_to(RUN)):checksum(p) for p in paths})
    print(out.name,checksum(out/'adapter_model.safetensors'))

if __name__=='__main__':
    a=DEST/'step-340'
    b=RUN/'exchange/step-640'
    blend(RUN/'balance/dual',[a,b])
    blend(RUN/'balance/steady',[INITIAL,a,b])
