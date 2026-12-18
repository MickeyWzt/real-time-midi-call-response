"""After research training export only the fitted parameter arrays."""
from .paths import MODELS
import numpy as np
import torch

if __name__=='__main__':
    for name in ('partner','phrase'):
        params = torch.load(MODELS/(name+'.pt'),map_location='cpu',weights_only=True)
        arrays = {k:v.numpy().copy() for k,v in params.items()}
        assert all(np.isfinite(x).all() and x.dtype==np.float32 for x in arrays.values())
        np.savez_compressed(MODELS/(name+'.npz'),**arrays)
        print(name,sum(x.size for x in arrays.values()))
