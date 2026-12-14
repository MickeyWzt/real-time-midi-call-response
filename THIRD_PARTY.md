# Third-party Components

This project builds on several third-party tools and models. They are not
redistributed in this repository unless explicitly noted.

## Anticipatory Music Transformer

The AMT backend uses the Anticipatory Music Transformer code and pretrained
models by John Thickstun, David Hall, Chris Donahue, and Percy Liang.

- Paper: https://arxiv.org/abs/2306.08620
- Code: https://github.com/jthickstun/anticipation
- Models: https://huggingface.co/stanford-crfm
- License of the upstream code: Apache License 2.0

Install the upstream package separately or vendor it according to the upstream
license terms.

The [AMT model release](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/amt-models-v1) distributes the original Stanford checkpoint under Apache 2.0 and the two adapters used in Motif Dialogue. Upstream notices accompany the downloads. [Model and training-data credits](models/README.md)

## Aria

The optional Aria backend expects locally downloaded model files. Model weights
are not included in this repository.

## MIDI and audio utilities

The realtime demo is designed for Windows with loopMIDI and an external or
virtual MIDI input. The desktop paper demo requires separate piano software. The browser instrument includes three adapted velocity layers of Salamander Grand Piano V3 by Alexander Holm under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). [Source and modifications](integrations/motif-dialogue-web/browser/public/piano/grand/credits.txt) · [Piano research models, credits and terms](integrations/motif-dialogue-web/browser/public/model/Piano-NOTICE.md)

The three WAV files in `examples/guitar/` contain an excerpt of a Guitar-TECHS performance licensed under CC BY 4.0. The piano comparison adds an MFP-generated response. The sampled-guitar example also uses sounds from the excerpt to perform a new response. [Source, credits and modifications](docs/guitar-input.md)

## Guitar Studio

The [Guitar Studio release](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v1) carries separate model and audio assets. The six models were trained for this application. The source checkout includes instructions to retrieve the files and check their SHA-256 hashes. Recording credits and licenses apply to each excerpt and adaptation, including the two three-mode listening files. No personal recordings or complete training corpora are bundled.

[Audio sources and changes](guitar-studio/examples/SOURCES.md) · [Training and splits](guitar-studio/training/README.md) · [Windows runtime notices](guitar-studio/THIRD_PARTY.md)

## Apple AudioUnit SDK

The optional Logic MIDI FX source references Apple's AudioUnit SDK as a pinned
Git submodule at commit `bd98b31feff57a15989fcfab4cd86dc63382b1ac`:
https://github.com/apple/AudioUnitSDK.git. The upstream SDK is licensed under
Apache License 2.0. Its contents are fetched separately with
`git clone --recurse-submodules` and are not embedded in the repository archive.
Any future binary distribution must include the applicable upstream notices.

## Excluded assets

The Git source checkout excludes:

- Hugging Face caches and model weights
- VST plugins and standalone audio software
- Apple AudioUnit SDK contents (pinned submodule reference only)
- full piano sample libraries
- thesis PDFs, private notes, and experiment logs
