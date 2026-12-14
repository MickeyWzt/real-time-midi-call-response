# Piano fine-tuning experiments

This directory covers the piano work after the V6 accompaniment pilot. For playback, use the [browser instrument](../../integrations/motif-dialogue-web/browser/README.md). The paper's frozen baseline is unchanged.

## Inputs

Use Python 3.12 and a CUDA environment with BF16 support. The training run used PyTorch 2.11.0 with CUDA 12.8. Install a suitable PyTorch build first and then run `python -m pip install -r requirements.txt`. Run all commands below in this directory. Start from an empty output directory.

1. Extract [amt-original.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-original.zip) and [amt-crd-accompaniment-lora.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v2/amt-crd-accompaniment-lora.zip) here. The directories should be `original/` and `crd/`. The V6 adapter is the training starting point. Use a separate folder for later inference packs.
2. Obtain [CRD](https://github.com/hu-music/Call-Response) and [MAESTRO v3 MIDI](https://magenta.tensorflow.org/datasets/maestro) from their authors. Put the original archives in `data_sources/CRD.zip` and `data_sources/maestro-v3.0.0-midi.zip`. The builder checks both SHA-256 hashes. See [data credits and terms](../../integrations/motif-dialogue-web/browser/public/model/Piano-NOTICE.md). MAESTRO-based adaptations follow [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
3. Use [splits.json](splits.json) to recover the song order, anchor pair IDs and fixed CRD split. It contains no notes. MAESTRO uses its official splits. Only training examples contribute gradients. Consecutive performance clips are proxies for continuations. Only CRD supplies annotated exchanges.

## Recreate the V7 training sequence

```sh
python piano_corpus.py
python train_piano_response.py train
python train_piano_dialogue.py
python train_piano_timing.py
python piano_touch.py
python piano_pedal.py
```

Check `data/expressive_piano_v1/manifest.json` against [the saved manifest](corpus-manifest.json). The JSONL hash reflects Windows line endings. Use the counts for cross-platform checks. The sequence uses 6,107 examples for response loss, 1,664 comparisons against synthetic copies and 1,120 timing-perturbed comparisons with additional regularization examples. These preferences are constructed. No listener votes enter training.

Under `runs/expressive_piano_v1/`, the selected LoRA checkpoints were `step-1527`, `dialogue/step-416` and `timing/step-280`. The last one supplies CRD in V7 and V8. The performance networks export `touch/touch.json` and `pedal/pedal.json`. Training on other hardware or software may yield different weights. Use the published artifacts for fixed-weight replication.
