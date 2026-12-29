# Music Dialogue model downloads

The [live piano](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/) offers Custom, CRD · V9, Jazz and Original. It shares one AMT Small checkpoint across all four modes. The archived V9 player below has three modes. See the [Live guide](../live-ui/README.md) and [piano experiments](../RESEARCH.md).

## Piano V9

[Download amt-piano-v9.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/amt-piano-v9.zip) · [Original base](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-original.zip) · [SHA-256](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/SHA256SUMS.txt) · [Play locally](../integrations/motif-dialogue-web/browser/README.md) · [Training](piano-training/README.md)

CRD uses different adapters for short and long calls. A local launcher reuses the original checkpoint and supports optional CUDA inference. The piano pack includes the ONNX graph, PEFT adapters and notices. Use one adapter at a time on the original. The V7 and V8 graph SHA-256 is `063442e5ef49523ba94812080bd2530b11b76ba489bf1f7fa91ace09a4e60913`. The CRD timing adapter is `crd/` with SHA-256 `56e41471690fbdec937197ffe246fc87ddfe5e83ee743ad5187c7b9e38579a1e`. Use the matching browser source because the newer graph takes a vector of candidate vocabulary rows. Jazz retains its original adapter.

For V9 the graph SHA-256 is `a3fa7db5bf57596743a8cf6433de48e5b8e1453f995e58eaa7e28c617ae519ad`. The graph uses index 0 for the original, 1 for jazz and 2 for the CRD timing adapter. CRD switches to index 3 for calls rounding to 400 centiseconds or longer. The long adapter in `long/` has SHA-256 `cc9adcd398ee6a6b2f0d85b82c16bb7c8dd76029adcc258eed7fea14decc8ec5`. Select `"long"` as the PEFT directory for this checkpoint. [Earlier graph and adapters for V7 and V8](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/amt-piano-v7.zip)

The new piano adaptations use MAESTRO v3 and CRD. See [research model credits and terms](../integrations/motif-dialogue-web/browser/public/model/Piano-NOTICE.md), including [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The paper baseline remains unchanged.

## Archived V6 downloads


These three checkpoints power the **原版**, **爵士** and **CRD** choices in Music Dialogue v6. For local inference, download the original once and add the adapter for the version you want. [Accompaniment release](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/amt-models-v2) · [Earlier melody-only CRD version](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/amt-models-v1)

| Website choice | Download | Weights |
| --- | --- | --- |
| 原版 · Original | [amt-original.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-original.zip) | Full Stanford AMT Small checkpoint and Transformers configuration |
| 爵士 · Jazz | [amt-jazz-lora.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-jazz-lora.zip) | Second-round Weimar Jazz Database adapter, using the relation-filtered phrases |
| CRD | [amt-crd-accompaniment-lora.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v2/amt-crd-accompaniment-lora.zip) | Accompaniment adapter trained on the melody, piano and available bridge tracks of annotated CRD pairs |

### Load a model locally

To play chords and a melody together, or compare all three models on the same call, run the browser instrument. It includes MIDI input, the website's AMT decoder and polyphonic playback. [Browser source and setup](../integrations/motif-dialogue-web/browser/README.md)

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

### V6 browser weights

The optional browser archive contains the exact ONNX graph used on the website. It uses the same FP32 checkpoint as external data. Supply the bytes of `original/pytorch_model.bin` as `weights.bin`. The scalar `int32` input `variant` selects 0 for original, 1 for jazz, or 2 for CRD. Each new phrase starts with an empty KV cache. [Browser graph](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v2/amt-browser-graph.zip) · [v2 checksums](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v2/SHA256SUMS.txt) · [Original and jazz checksums](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/SHA256SUMS.txt)

### Provenance of V6

- **Original** uses Stanford CRFM's `music-small-800k`, revision `fa800530aa1126dd6b58b38f3bdb8fcec9c9d4f5`. The upstream authors are John Thickstun, David Hall, Chris Donahue and Percy Liang. The model card specifies Apache License 2.0. [Stanford model card](https://huggingface.co/stanford-crfm/music-small-800k/blob/fa800530aa1126dd6b58b38f3bdb8fcec9c9d4f5/README.md) · [AMT paper](https://arxiv.org/abs/2306.08620)
- **Jazz** continued a pilot adapter trained on Essen folk tunes from the music21 corpus. The second round used solo phrases selected for melodic or rhythmic relationships from the Weimar Jazz Database, made available under ODbL 1.0, with individual database contents under DbCL 1.0. Credit to the Jazzomat Research Project and Pfleiderer, Frieler, Abeßer, Zaddach and Burkhart (eds.), *Inside the Jazzomat* (2017). [Weimar Jazz Database](https://jazzomat.hfm-weimar.de/dbformat/dboverview.html) · [ODbL](https://opendatacommons.org/licenses/odbl/1-0/) · [DbCL](https://opendatacommons.org/licenses/dbcl/1-0/) · [Essen folk song corpus](https://ifdo.ca/~seymour/runabc/esac/esacdatabase.html)
- **CRD** uses the annotated POP909 excerpts released by Hu et al. It retains simultaneous notes, independent key durations and overlapping bass and upper voices at 10 ms resolution. The 512 training songs, role IDs, song splits, rank and 256 optimizer steps match the previous melody-only pilot. The added parts increase the number of training tokens. On 60 held-out full-score responses, per-token negative log likelihood was 1.984 for this adapter and 2.135 for the melody-only adapter. On the melody-only references the values were 2.441 and 2.146, respectively. [CRD dataset and paper](https://github.com/hu-music/Call-Response) · [POP909 dataset](https://github.com/music-x-lab/POP909-Dataset)

| Unpacked file | SHA-256 |
| --- | --- |
| `original/pytorch_model.bin` | `45af5006d529a19af3654c729192c072f3aeb9e7e13e9eaf92c19bfd7c87e4d8` |
| `jazz/adapter_model.safetensors` | `85eebe6d4b51743c6c9338feeefdee6668712c5af8df93b89531fef5a8817f6f` |
| `crd/adapter_model.safetensors` | `59ae80be4a9af1cd7a671cf603f5e4c33a90039da0b6d2ddae1797112c924014` |
| `browser/amt-variants.onnx` | `302f676972aaaf63bb61806389e80530a8ad64d82f5646c522ece10d55156c71` |
