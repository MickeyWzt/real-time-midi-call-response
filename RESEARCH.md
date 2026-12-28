# Music Dialogue · Research and reproduction

[Home](README.md) · [中文首页](README.zh-CN.md) · [Listening guide](LISTENING.md) · [Paper PDF](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)

Three questions guide the work. When should a piano answer? What should it carry over from the phrase it heard? How can two guitars share the same beat? Each question needs a different test.

## The frozen piano model

**[Adapting a Frozen Anticipatory Music Transformer for Turn-Based MIDI Call-and-Response](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)**  
Wang Zitong and Hu Sitong · [Source](paper/) · [Release v1.2.0](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/v1.2.0) · [Zenodo](https://doi.org/10.5281/zenodo.22241768)

A pianist can pause in the middle of a phrase. Answer too early and the system interrupts. Wait too long and the musical turn can fall apart. We kept the weights of the Anticipatory Music Transformer (AMT) fixed and changed how the surrounding software listens, generates and plays the reply.

The system estimates an endpoint from MIDI activity. It can start decoding before that decision is final. It applies phrase constraints and schedules MIDI playback once the turn is committed.

### What the paper measured

| Question | Evidence | Result |
| --- | --- | --- |
| Did controls change the structure of the answer? | 27,000 harmonized Call100 trials | Mean structural compliance rose from 0.560968 to 0.732610. The motif baseline scored 0.020072 higher than controlled AMT. |
| Did the system interrupt less often? | 2,000 endpoint replay rows, two-second deadline | The adaptive method made 34 premature commitments, compared with 50 for a fixed 800 ms wait. The last Note Off served as a proxy for the phrase ending. |
| Could the first generated event be ready sooner? | 18,000 scheduler replay rows | With 150 ms of overlap, the modeled lower bound fell from 101.543 ms to 86.545 ms. This replay stops before MIDI delivery and audible sound. |

The published study contains no listener preference evaluation. These experiments cover the frozen model. They do not evaluate the later piano adapters or the audio guitar system.

<details>
<summary><strong>Statistics, ablations and measurement definitions</strong></summary>

- **Structure.** Raw A0 and controlled A6 came from one seeded batch, rescored with `structural_compliance_v1.1`. The mean difference was +0.171642. The 95% bootstrap interval clustered by call was [0.157901, 0.185151].
- **Relationship to the call.** Comparing matched with mismatched calls, the controlled-minus-raw onset-profile contrast was +0.020016 [0.006927, 0.033105]. The interval-bigram contrast was −0.096715 [−0.113257, −0.080172]. These intervals use a call jackknife that rebuilds the comparison bank. Equal-source weighting kept both directions. Leaving out other replies from the same source cluster gave +0.020266 and −0.096742 respectively, with inconclusive contour results.
- **Ablation.** Over 63,000 A0–A6 rows, the remaining-components score rose from 0.558971 to 0.676704. A3 always returned an answer, so A4 invoked the phrase fallback 0 times in 9,000 trials. A3 and A4 were byte-identical. The 41.24% figure concerns event repair.
- **Endpoint.** The custom premature-sensitive score PS-F1 was 0.619 [0.523, 0.711] for adaptive detection and 0.500 [0.400, 0.590] for the fixed wait. A premature commitment counts in both FP and FN. TP counts successes, FP counts premature turns and FN counts premature, late and missed turns.
- **Scheduling.** The mean reduction clustered by call was 14.999 ms [10.152, 20.494]. Misses of the 80 ms readiness target fell from 20.744% to 5.244%. The replay does not establish that AMT decodes faster.

</details>

## Piano adaptation

The next step was to change what the model learned from a phrase. Low-rank adaptation (LoRA) adds small trainable matrices while leaving the underlying AMT weights fixed.

**CRD** supplies annotated calls and responses. **MAESTRO** supplies real piano performances. Adjacent MAESTRO excerpts serve as examples of continuation. The performer did not label them as conversations.

| Version | What changed |
| --- | --- |
| V7 | Starting from the V6 accompaniment adapter, training used 6,107 response examples, 1,664 comparisons with synthetic copies and 1,120 comparisons with timing perturbations, plus regularization examples. The comparisons were constructed in software. |
| V8 | The V7 graph and playing parameters stayed the same. The launcher could reuse a cached local checkpoint. |
| CRD · V9 | A further 2,040 training pairs and 1,280 synthetic comparisons informed the long-phrase adapter. V9 kept the previous short-phrase adapter and updated velocity and pause handling. |
| 特调版 | The default Live mode adapts both short and long variants further with paired piano exchanges. |

In the last two modes the player rounds the call duration to 10 ms. At four seconds or longer it uses the long adapter. Jazz and Original remain separate options. The four modes share one AMT Small checkpoint.

### What changed in the tests?

**Timing.** With simulated MIDI in Edge on one computer, median time from the last key release to the first Web Audio playback call was **1,088 ms for V8** and **607 ms for V9**, across 18 runs each. Load varied. These measurements exclude initial model loading, physical MIDI input, the audio interface and the speakers. They do not measure the current default mode.

**Playing dynamics.** On held-out MAESTRO excerpts, velocity mean absolute error fell from 10.60 to 10.39. On CRD multitrack examples it rose from 7.91 to 8.27. The change did not help every source equally.

[Training recipe](models/piano-training/README.md) · [Model files](models/README.md) · [Evaluation notes](results/piano-dialogue/README.md) · [Timing log](results/piano-dialogue/latency.csv) · [Matched calls](results/piano-dialogue/comparison.csv) · [Live source](live-ui/)

## Guitar audio

The duet engine and transcription test answer different questions. One concerns the next sound a second guitarist might play. The other concerns identifying notes that a guitarist has already played.

**Playing together.** The V3 interaction network learned from 100 GuitarSet pairs and 21 GuitarDuets pairs, about 98 minutes of aligned parts. A unidirectional GRU processes the player's audio and the system's own past output in 40 ms blocks. The interaction network predicts upcoming attacks, density, dynamics, duration and pitch class. Rhythm estimates, phrase modeling and playing constraints help select the next pluck. A block duration alone cannot tell us when a guitarist will hear the result.

**Transcription.** In the Preview 4 offline test, one held-out guitarist contributed 30 recordings. A prediction could match one annotated note with the same pitch and an onset within 50 ms. The system matched 2,036 notes, missed 143 and added 125. That gives **93.82% note F1**. The 50 ms window is a scoring tolerance. Quiet notes and dense strums remain difficult.

**Playing from the same score.** Versions 06 and 07 received identical transcriptions. The mean loudness error in active audio fell from 6.43 to 6.05 dB. It improved on 27 recordings and worsened on three. This comparison used one held-out player. End-to-end latency through a physical guitar interface and headphones remains unmeasured.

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

To inspect the other analysis commands and run the targeted tests, use the following commands.

```powershell
python -m compileall code
python code/run_call100_ablation_latency.py --help
python code/build_harmonized_call100_evaluation.py --help
python code/run_endpoint_benchmark.py --help
python code/analyze_call_response_association.py --help
python code/test_evaluation_integrity.py
python code/test_endpoint_benchmark.py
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

Code and documentation use the [MIT License](LICENSE). Check the [third-party terms](THIRD_PARTY.md) and [piano model notice](docs/live-ui/model/Piano-NOTICE.txt) before reusing weights or recordings.
