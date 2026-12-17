# Sources, changes and notices

Project code follows the [repository license](LICENSE). The runtime, audio and data have their own notices. No endorsement by the contributors below is implied.

## Instrument recordings and examples

The following libraries contain modified single-note or contact sounds. Sources were segmented, checked for pitch and onset, levelled, resampled, and encoded as indexed FLAC entries. Where noted, source credits and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) also apply to the modified clips.

- **electric** · Hegel Pedroza, Gerardo Meza and Iran R. Roman, [EGFxSet](https://zenodo.org/records/7044411), Clean, CC BY 4.0.
- **articulations and selected touch notes** · Hegel Emmanuel Pedroza Villalobos, Termeh Taheri, Wallace Abreu, Ryan M. Corey and Iran R. Roman, [Guitar-TECHS](https://zenodo.org/records/14963133), P1 isolated notes, mutes and harmonics, CC BY 4.0.
- **touch, touch_bridge and contact** · Marco Fiorini, Nicolas Brochec, Joakim Borg and Riccardo Pasini, [EG-IPT](https://zenodo.org/records/15205644), DI playing techniques and contact noises, CC BY 4.0.
- **soundboard** · Domenico Stefani, Luca Turchet and the Creative, Intelligent, and Multisensory Interactions Laboratory, [AG-PT-set](https://zenodo.org/records/10159492), acoustic guitar single contacts, CC BY 4.0.
- **steel, nylon** · Meta Steel Guitar and Meta Nylon Guitar, [Meta Open Sound](https://github.com/facebookincubator/Meta-open-sound), [CC0](Meta-CC0.txt).
- See [examples and transformations](examples/SOURCES.md) and [Klangio's Apache license](examples/Klangio-LICENSE.txt) for the practice clips. The local-only sessions mentioned in the source notes are absent.

## Acoustic measurements and learned parameters

Selected impulse responses and resonance measurements were shortened, normalized or converted to filters. Sources under CC BY 4.0 include [UPV_RIR_DB](https://zenodo.org/records/19371528) by Jesús García Gamborino, Laura Fuster, Daniel De la Prida, Luis A. Azpicueta-Ruiz and Gema Piñero, [Detmold room impulse responses](https://zenodo.org/records/4007388) by Sebastià Vicenç Amengual Garí, Banu Sahin, Dusty Eddy and Malte Kob, and [bridge mobility measurements](https://zenodo.org/records/4604577) by Robert Mores. Training references also include [EGDB-PG](https://zenodo.org/records/19542613) by Yu-Hua Chen, the credited practice and recording datasets, [GuitarJam](https://huggingface.co/datasets/Julian-br/GuitarJam) and the [Jazzomat Research Project's Weimar Jazz Database](https://jazzomat.hfm-weimar.de/dbformat/dboverview.html) under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The original training databases and private takes are not distributed.

## macOS dependencies

Source URLs, versions and SHA-256 values for both architectures are in [mac-lock.json](mac-lock.json). Notices in the upstream distributions are preserved in the support archives and installed runtime. CPython 3.12.13 comes from [Astral python-build-standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20260510). The Python license and dependency licenses are included with the runtime. Binary wheels from PyPI include NumPy, SciPy, SoundFile with libsndfile, sounddevice with PortAudio, cffi, pycparser and typing_extensions. See each wheel's dist-info and bundled library notices. Source projects include [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy), [SoundFile](https://github.com/bastibe/python-soundfile), [libsndfile](https://github.com/libsndfile/libsndfile), [sounddevice](https://github.com/spatialaudio/python-sounddevice), [PortAudio](https://github.com/PortAudio/portaudio) and [cffi](https://github.com/python-cffi/cffi).
