# Motif Dialogue model downloads

These three checkpoints power the **原版**, **爵士** and **CRD** choices in Motif Dialogue v5. For local inference, download the original once and add the adapter for the version you want. [GitHub Release](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/amt-models-v1)

| Website choice | Download | Weights |
| --- | --- | --- |
| 原版 · Original | [amt-original.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-original.zip) | Full Stanford AMT Small checkpoint and Transformers configuration |
| 爵士 · Jazz | [amt-jazz-lora.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-jazz-lora.zip) | Second-round Weimar Jazz Database adapter, using the relation-filtered phrases |
| CRD | [amt-crd-lora.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-crd-lora.zip) | Adapter trained on manually annotated POP909 call–response pairs from CRD |

## Load a model locally

Extract the archives into one directory so it contains `original/config.json` and, for the tuned versions, `jazz/adapter_config.json` or `crd/adapter_config.json`. Run this example from that directory. The tested environment used PyTorch 2.11.0, Transformers 5.9.0 and PEFT 0.20.0.

```python
import torch
from transformers import AutoModelForCausalLM

variant = "crd"  # "original", "jazz", or "crd"
model = AutoModelForCausalLM.from_pretrained("original", local_files_only=True)
if variant in ("jazz", "crd"):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, variant, local_files_only=True)

model.eval()
# AMT autoregressive prefix, then a C4 note at time 0 with duration 0.20 s.
with torch.inference_mode():
    logits = model(torch.tensor([[55026, 0, 10020, 11060]])).logits
print(logits.shape)  # torch.Size([1, 4, 55028])
```

Both adapters apply rank-8 LoRA with alpha 16 to the 12 attention QKV projections. Load each on the original. The jazz weights already include the earlier folk training. The input uses instrument ID 0. The jazz decoder samples reply notes on ID 0 and the CRD decoder samples reply notes on ID 1. The website plays all three through the selected timbre.

## Browser weights

The optional browser archive contains the exact ONNX graph used on the website. It uses the same FP32 checkpoint as external data. Supply the bytes of `original/pytorch_model.bin` as `weights.bin`. The scalar `int32` input `variant` selects 0 for original, 1 for jazz, or 2 for CRD. Each new phrase starts with an empty KV cache. [Browser graph](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-browser-graph.zip) · [SHA-256 checksums for the archives](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/SHA256SUMS.txt)

## Provenance

- **Original** uses Stanford CRFM's `music-small-800k`, revision `fa800530aa1126dd6b58b38f3bdb8fcec9c9d4f5`. The upstream authors are John Thickstun, David Hall, Chris Donahue and Percy Liang. The model card specifies Apache License 2.0. [Stanford model card](https://huggingface.co/stanford-crfm/music-small-800k/blob/fa800530aa1126dd6b58b38f3bdb8fcec9c9d4f5/README.md) · [AMT paper](https://arxiv.org/abs/2306.08620)
- **Jazz** continued a pilot adapter trained on Essen folk tunes from the music21 corpus. The second round used solo phrases selected for melodic or rhythmic relationships from the Weimar Jazz Database, made available under ODbL 1.0, with individual database contents under DbCL 1.0. Credit to the Jazzomat Research Project and Pfleiderer, Frieler, Abeßer, Zaddach and Burkhart (eds.), *Inside the Jazzomat* (2017). [Weimar Jazz Database](https://jazzomat.hfm-weimar.de/dbformat/dboverview.html) · [ODbL](https://opendatacommons.org/licenses/odbl/1-0/) · [DbCL](https://opendatacommons.org/licenses/dbcl/1-0/) · [Essen folk song corpus](https://ifdo.ca/~seymour/runabc/esac/esacdatabase.html)
- **CRD** used the melody track of POP909 and the call–response annotations released by Hu et al. The pilot trained for 256 optimizer steps across 512 distinct training songs. [CRD dataset and paper](https://github.com/hu-music/Call-Response) · [POP909 dataset](https://github.com/music-x-lab/POP909-Dataset)

| Unpacked file | SHA-256 |
| --- | --- |
| `original/pytorch_model.bin` | `45af5006d529a19af3654c729192c072f3aeb9e7e13e9eaf92c19bfd7c87e4d8` |
| `jazz/adapter_model.safetensors` | `85eebe6d4b51743c6c9338feeefdee6668712c5af8df93b89531fef5a8817f6f` |
| `crd/adapter_model.safetensors` | `387bb933aa234963ffbb832876760b4fdfd288bf67f99d6b2f5e8553944540b9` |
| `browser/amt-variants.onnx` | `fd0132b08b4d8b583ff9ad2f0756eb26cfa256b5a005773d3c070f8dc9380c07` |
