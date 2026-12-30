# Music Dialogue · Research and reproduction

[Home](README.md) · [中文版](RESEARCH.zh-CN.md) · [Piano](#piano-adaptation) · [Guitar](#guitar-audio) · [Reproduction](#reproduce-the-original-study) · [Paper PDF](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)

Music Dialogue uses MIDI for piano exchanges and continuous audio for guitar duets. The original study tested when a piano reply should begin and how to shape it. Later experiments trained piano adapters and a separate network for duet decisions. Each section below identifies the software version, test inputs and limits of the results.

## The frozen piano model

**[Adapting a Frozen Anticipatory Music Transformer for Turn-Based MIDI Call-and-Response](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)**  
Wang Zitong and Hu Sitong · [Source](paper/) · [Release v1.2.0](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/v1.2.0) · [Zenodo](https://doi.org/10.5281/zenodo.22241768)

A pianist can pause in the middle of a phrase. Answer too early and the system interrupts. Wait too long and the musical turn can fall apart. We kept the weights of the Anticipatory Music Transformer (AMT) fixed and changed how the surrounding software listens, generates and plays the reply.

The system estimates the end of a phrase from the timing of MIDI events. During a pause it can start generating a reply and discard that candidate if the pianist resumes. It constrains pitch range and phrase length, then schedules MIDI playback once it commits to the turn.

### What the paper measured

| Question | Evidence | Result |
| --- | --- | --- |
| Did controls change the structure of the answer? | 27,000 harmonized Call100 trials | Mean structural compliance rose from 0.560968 to 0.732610. The motif baseline scored 0.020072 higher than controlled AMT. |
| Did the system interrupt less often? | 2,000 endpoint replay rows across conditions. Each method used the same 100 calls with a two-second deadline. | The adaptive method made 34 premature commitments, compared with 50 for a fixed 800 ms wait. The last Note Off served as a proxy for the phrase ending. |
| Could the first generated event be ready sooner? | 18,000 scheduler replay rows | With 150 ms of overlap, the modeled lower bound fell from 101.543 ms to 86.545 ms. This replay stops before MIDI delivery and audible sound. |

The paper evaluates the frozen model only. Listener preferences, later piano adapters and the guitar system fall outside its scope.

<details>
<summary><strong>Statistics, ablations and measurement definitions</strong></summary>

- **Structure.** Raw A0 and controlled A6 came from one seeded batch, rescored with `structural_compliance_v1.1`. The mean difference was +0.171642. The 95% bootstrap interval clustered by call was [0.157901, 0.185151].
- **Relationship to the call.** Comparing matched with mismatched calls, the controlled-minus-raw onset-profile contrast was +0.020016 [0.006927, 0.033105]. The interval-bigram contrast was −0.096715 [−0.113257, −0.080172]. These intervals use a call jackknife that rebuilds the comparison bank. Equal-source weighting kept both directions. Leaving out other replies from the same source cluster gave +0.020266 and −0.096742 respectively, with inconclusive contour results.
- **Ablation.** Over 63,000 A0–A6 rows, the remaining-components score rose from 0.558971 to 0.676704. A3 always returned an answer, so A4 invoked the phrase fallback 0 times in 9,000 trials. A3 and A4 were byte-identical. The 41.24% figure concerns event repair.
- **Endpoint.** The custom premature-sensitive score PS-F1 was 0.619 [0.523, 0.711] for adaptive detection and 0.500 [0.400, 0.590] for the fixed wait. A premature commitment counts in both FP and FN. TP counts successes, FP counts premature turns and FN counts premature, late and missed turns.
- **Scheduling.** The mean reduction clustered by call was 14.999 ms [10.152, 20.494]. Misses of the 80 ms readiness target fell from 20.744% to 5.244%. The replay does not establish that AMT decodes faster.

</details>

## Piano adaptation

Low-rank adaptation (LoRA) trains a small set of additional weights while keeping AMT Small fixed. The [Call-Response Dataset (CRD)](https://github.com/hu-music/Call-Response) provides annotated exchanges drawn from [POP909](https://github.com/music-x-lab/POP909-Dataset). [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) provides piano performances. Adjacent excerpts give examples of how a phrase continues. The performers did not label these excerpts as exchanges.

### From a single melody to accompaniment

The first CRD adapter used melody alone. V6 preserved simultaneous notes, individual durations and the overlap between bass and upper voices at 10 ms resolution. Both runs used the same 512 training songs, data splits, role IDs and 256 optimizer steps. The adapters used rank 8 and alpha 16 on the 12 attention QKV projections. Adding accompaniment increased the number of training tokens.

On 60 held-out full-score answers, per-token negative log likelihood fell from 2.135 to 1.984. On melody-only references it rose from 2.146 to 2.441. A lower value means that the model assigned more probability to the reference notes. These two sets favor different adapters. [V6 models and evaluation](models/README.md)

### V7 and V8

V7 started with the V6 accompaniment adapter. The last two stages used comparisons generated in software, with additional examples to retain earlier skills. No listener votes entered the loss.

| Training step | Data | Objective |
| --- | --- | --- |
| [Learn continuations](models/piano-training/train_piano_response.py) | 6,107 examples | Predict the reference answer given the opening phrase. |
| [Reduce unchanged echoes](models/piano-training/train_piano_dialogue.py) | 1,664 comparisons | Favor the reference over a copy of the input, allowing repeated bass or inner voices. |
| [Vary the input timing](models/piano-training/train_piano_timing.py) | 1,120 comparisons | Stagger note onsets and vary key durations in the input to simulate small differences between fingers. Keep the reference answer. |

V8 retained the V7 ONNX graph and performance parameters. The local launcher could find, verify and reuse a cached AMT checkpoint.

### CRD · V9 and the current Live default

A candidate trained for longer calls sometimes dropped accompaniment or the upper voice on short inputs. V9 kept the V8 short-call adapter and used another 2,040 training pairs and 1,280 synthetic comparisons for the long-call path. The deployed long adapter averages corresponding LoRA tensors from three checkpoints on the same training path. V9 also changed velocity and pause handling and kept the V7 pedal model.

The default Live mode (**Custom**) further adapts both variants with paired piano examples. Both this mode and CRD · V9 round call duration to the nearest 10 ms and use the long adapter at **4 seconds or more**. Shorter calls use the short adapter. Jazz and Original remain selectable. All four modes share one AMT Small checkpoint and run locally in the browser.

### What changed in the tests?

**V6 to V7.** With nine development inputs and six seeds per input, the moving upper voice over sustained bass check went from 22/24 to 24/24. On six additional held-out performance excerpts both versions passed the two-voice check only twice. These are structural checks.

**V8 to V9 timing.** On the same computer in Edge, 18 simulated MIDI trials per version gave a median of **1,088 ms for V8** and **607 ms for V9**. The clock ran from the last key release to the first Web Audio playback call. Load varied. The timing includes endpoint detection and inference but excludes initial loading, physical MIDI input, the audio interface and speakers. The current default mode was outside this comparison.

**Notes and dynamics.** Across 78 matched calls, all 53 short calls retained their pitches, onsets and durations after 10 ms alignment. All 25 long calls changed. On held-out MAESTRO excerpts, velocity mean absolute error fell from 10.60 to 10.39. On CRD multitrack examples it rose from 7.91 to 8.27. Independent listener preferences remain unmeasured.

[Training recipe](models/piano-training/README.md) · [Model files](models/README.md) · [Evaluation notes](results/piano-dialogue/README.md) · [Timing log](results/piano-dialogue/latency.csv) · [Matched calls](results/piano-dialogue/comparison.csv) · [Live source](live-ui/)

## Guitar audio

A guitar supplies continuous audio. The system must estimate musical events before it can decide how to respond. Three tasks have separate evaluations here. A duet model predicts what to play next, transcription estimates the notes in a recording, and two renderers play the same estimated score.

| Stage | Change |
| --- | --- |
| [V1](guitar-studio/) | Group near-simultaneous notes in a strum as one gesture. Rearrange sounds from a recording into a reply after the player finishes. |
| [V2 archive](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v2-final) | Added optional synchronized accompaniment, drum patterns and a local practice library alongside turn-taking. The archive preserves this separate Mac prototype and its test history. |
| [V3 Previews 1–2](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2) | Play while listening. The second part can carry a melody over chords or move to lower accompaniment under a solo. Preview 2 adjusted the playback mix. |
| [V3 Preview 3](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.3) | Use demonstrations to guide note density, dynamics and decay. |
| [V3 Preview 4](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) | Combine two live modes with offline transcription and replay. The second guitar can stop with the player or take over after about two seconds of silence. A long rest can trigger an unintended handoff. |

### Playing together

The V3 interaction network has **211,010 parameters**. Training used 100 GuitarSet pairs and 21 GuitarDuets pairs, about 98 minutes of aligned parts. GuitarSet players overdubbed their own parts. GuitarDuets contains human duets with approximate onset labels estimated from audio.

A unidirectional GRU reads the player's audio and the system's previous output in 40 ms blocks. The interaction network predicts onsets, density, dynamics, duration and pitch class 40–120 ms ahead. Rhythm estimates, phrase modeling and fingering constraints help choose the next pluck.

The [duet test](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/reports/test.json) kept each part's own history fixed to recorded audio. The table reports mean onset average precision (AP) across pairs. Higher scores indicate better ranking of likely onsets.

| Test set | Both parts | Own part only | Other part delayed by 1.6 s |
| --- | ---: | ---: | ---: |
| GuitarDuets, 8 pairs | 0.543 | 0.506 | 0.452 |
| GuitarSet, player 05, 30 pairs | 0.428 | 0.442 | 0.406 |

Access to the other part helped on average in GuitarDuets and slightly hurt on GuitarSet. AP excludes the final playing constraints. Some test examples informed later adjustments to waiting thresholds, so a fresh end-to-end evaluation needs new material.

### Transcription and replay

**Offline transcription.** One held-out GuitarSet player contributed 30 solo recordings. A prediction could match one annotated note with the same pitch and an onset within 50 ms. Of 2,179 annotated notes, 2,036 matched and 143 were missed. There were 125 extra detections. This gives **93.82% note F1**. The 50 ms window is a scoring tolerance. Quiet notes and dense strums remain difficult.

**Playing the same score.** Renderers 06 and 07 received identical transcriptions. Mean loudness error in active audio fell from 6.43 to 6.05 dB. It improved on 27 recordings and worsened on three. This comparison excludes the practice mode that also receives dynamics extracted from the target recording. The main test covered one new player and included no listener ratings.

**Timing.** In a paced software replay, the buffer covered 5 late blocks out of 12,773 in low-latency mode. The stable setting added 40 ms of waiting and delivered all 4,598 blocks on time. The 40 ms processing block and the prediction window describe the software. Latency from a physical pluck through an audio interface to the headphones still needs measurement.

[V3 code](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3) · [Architecture and training](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/README.md) · [Duet corpus](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/reports/corpus.json) · [Duet tests](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/reports/test.json) · [Preview 4 results](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/PREVIEW-4.md) · [Instrument and data credits](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/credits-07.txt)

## Reproduce the original study

Use the repository root for the commands below. The original MIDI studio and the [current piano player](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/) have different launchers. See the [current local player guide](live-ui/README.md) for the newer instrument.

<details>
<summary><strong>Original MIDI studio and DAW routing</strong></summary>

See the [Windows setup](COLLABORATION_WINDOWS.md) or [macOS and Logic guide](MAC_DEMO.md). On Windows, use Python 3.12 and a separate environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create virtual MIDI ports such as `Python_IN` and `Python_OUT`, then start the local studio.

```powershell
python code/interface_backend.py --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. Check your device names before choosing the input and output.

```powershell
python code/live_call_response.py --list-ports
```

For the command-line player, replace the example port names with your own.

```powershell
python code/live_call_response.py `
  --backend amt `
  --model-id stanford-crfm/music-small-800k `
  --input-port "Python_IN" `
  --output-port "Python_OUT" `
  --monitor-input `
  --latency-mode fast `
  --musical-control `
  --live-stop-on-target-notes
```

</details>

<details>
<summary><strong>Evidence files and provenance</strong></summary>

Use the harmonized scores for the paper. Read the [v1.0.0 correction](results/call100_objective_search/LEGACY_NOTICE.md) for details of the earlier labeling error.

| Topic | Data and audit records |
| --- | --- |
| Calls and scoring | [Public Call100 manifest](results/call100_dataset/call100_manifest_public.csv) · [Scoring specification](results/call100_harmonized_evaluation/score_spec.json) · [Harmonized trial metrics](results/call100_harmonized_evaluation/harmonized_trial_metrics.csv) |
| Primary comparisons | [Candidate comparisons](results/paper_clustered_statistics/candidate_clustered_comparisons.csv) · [Stepwise ablations](results/paper_clustered_statistics/ablation_clustered_stepwise.csv) · [Latency comparisons](results/paper_clustered_statistics/latency_clustered_comparisons.csv) · [Clustered statistics report](results/paper_clustered_statistics/report.md) |
| Endpoint and scheduling | [Endpoint benchmark](results/endpoint_benchmark_call100/endpoint_condition_summary.csv) · [Latency event log](results/call100_ablation_latency/latency_log_all_trials.csv) · [Latency by condition](results/call100_ablation_latency/latency_summary_by_condition.csv) · [Preload on/off comparison](results/call100_ablation_latency/preload_on_off_comparison.csv) · [Scheduler replay provenance](results/call100_ablation_latency/scheduler_replay_provenance.json) |
| Ablation | [Ablation trial metrics](results/call100_ablation_latency/ablation_trial_metrics.csv) · [Ablation validation](results/call100_ablation_latency/ablation_validation_summary.json) |
| Relationship to the input | [Feature associations](results/call_response_association/candidate_association_summary.csv) · [Association contrasts](results/call_response_association/candidate_association_comparisons.csv) · [Association provenance](results/call_response_association/provenance.json) · [Source-cluster sensitivity](results/call_response_association/source_excluded_mismatch_sensitivity.csv) |
| Integrity and scope | [Evaluation integrity report](results/evaluation_integrity_audit/integrity_report.md) · [Runtime revalidation](results/evaluation_integrity_audit/runtime_revalidation_20260816.json) · [Legacy listening notice](results/blind_listening_final/LEGACY_NOTICE.md) |

</details>

<details>
<summary><strong>Run verification and regression checks</strong></summary>

For a lightweight check without model weights, MIDI hardware or generated files, start here.

```powershell
python -m pip install mido
python -m compileall code
python code/run_call100_objective_search.py --help
python code/run_call100_ablation_latency.py --help
python code/build_harmonized_call100_evaluation.py --help
python code/run_endpoint_benchmark.py --help
python code/test_evaluation_integrity.py
python code/test_endpoint_benchmark.py
```

For the call-response association analysis, also run the following.

```powershell
python code/analyze_call_response_association.py --help
python code/test_call_response_association.py
```

After installing the optional studio dependencies, run the regression suite.

```powershell
python -m unittest discover -s code -p 'test_*.py'
```

Regenerating every output requires the Call100 MIDI inputs and third-party weights. The DOI archive excludes generated MIDI batches, model caches, sample libraries, DAWs, raw runs, participant data and credentials.

</details>

## Code, data and citation

[Original MIDI engine](code/) · [Browser source](live-ui/) · [Browser build](docs/live-ui/) · [Piano models](models/) · [Paper](paper/) · [Results](results/) · [Website files](docs/)

For guitar development, use the [tagged V3 tree](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3). The [main-branch guitar folder](guitar-studio/) contains V1. The [audio-to-MIDI bridge](docs/guitar-input.md) sends notes to the piano model.

Cite the archived software version for the frozen-AMT study. The [series DOI](https://doi.org/10.5281/zenodo.20838083) covers all versions. [CITATION.cff](CITATION.cff) provides the same metadata for citation tools.

```bibtex
@software{wang_hu_2026_realtime_midi_call_response,
  author = {Wang, Zitong and Hu, Sitong},
  title = {Adapting a Frozen Anticipatory Music Transformer for Turn-Based MIDI Call-and-Response},
  year = {2026},
  version = {1.2.0},
  doi = {10.5281/zenodo.22241768},
  url = {https://doi.org/10.5281/zenodo.22241768}
}
```

Code and documentation use the [MIT License](LICENSE). MAESTRO-based piano adaptations use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Check the [third-party terms](THIRD_PARTY.md) and [piano model notice](docs/live-ui/model/Piano-NOTICE.txt) before reusing weights or recordings.
