# Music Dialogue

**[在线钢琴 · Play piano](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/)** &nbsp;·&nbsp; **[吉他 V3 · Try guitar](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4)** &nbsp;·&nbsp; [现场演示 · Watch 3:23](https://mickeywzt.github.io/real-time-midi-call-response/assets/live-midi-call-response-demo.mp4) &nbsp;·&nbsp; [论文 · Paper](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)

Music Dialogue listens as you play. On piano, compare four AI replies to the same MIDI phrase. On guitar, play a duet, pause to hand over the lead, then come back in.

用键盘弹一段旋律，比较四种模型的回应。用吉他合奏时，可以停下来让 AI 接着独奏，再重新加入。

## 钢琴 · Music Dialogue Live

[打开网页版 / Open in browser](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/) · [本机运行 / Local setup](live-ui/README.md) · [钢琴源码 / Source](live-ui/)

默认使用 **特调版**。首次使用 AI 接句，请在 **Settings** 中点 **Download 512 MB**，或选择已有的 `pytorch_model.bin`。模型加载后，点 **Demo** 就能试听，无需外接键盘。在左上角切换模型，就能比较它们对同一句的回应。

1. **Load the model.** In **Settings**, download AMT Small once (512 MB) or select a local checkpoint with **Open file**. All four modes share it. **Piano only** means you can play while AI replies are unavailable.
2. **Give it a phrase.** Click **Demo** for a four-bar example, use the computer keyboard, or select **MIDI input**. Try holding a chord under a melody, then release the keys. The piano roll shows your call in blue and the generated reply in red.
3. **Compare replies.** Switch between **特调版** (default), **CRD · V9**, **Jazz** and **Original** in the top-left menu. The player keeps the last call and random seed so you can hear what changes. **Loop reply** repeats a finished answer.

**特调版** and **CRD · V9** each use separate short- and long-phrase adapters. The player rounds the call length to 10 ms and switches to the long-phrase adapter at four seconds. MIDI velocity and sustain pedal (CC64) are supported.

[Model files and sources](models/README.md) · [Training](models/piano-training/README.md) · [Piano comparisons](results/piano-dialogue/README.md) · [Model credits and terms](docs/live-ui/model/Piano-NOTICE.txt)

## 吉他 · Guitar V3 Preview 4

[Windows x64 下载与试听 / Download and listen](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) · [使用说明和测试 / Guide and results](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/PREVIEW-4.md) · [V3 源码与模型 / Source and models](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3)

吉他版支持自动扒谱、按谱重弹和现场合奏。可以导入单人演奏的 WAV 或 FLAC 录音，也可以通过声卡接入吉他。选择接力模式后，弹几小节，停约两秒，等 AI 接过独奏再加入。

| Platform | Build | What to open |
| --- | --- | --- |
| Windows x64 | [Preview 4 · 137 MB](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) | Extract the unsigned portable ZIP, open the included launcher and select **4** for the self-test. |
| macOS · Apple silicon and Intel | [Preview 2](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2) | Choose the Mac ZIP for the earlier duet player. Preview 4 has no packaged Mac build. |
| Listening only | [Preview 4 audio and comparisons](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) | Start with the 29-second WAV or download the HTML page for nine offline comparisons. |

- **Transcribe and replay.** Import a solo guitar WAV or FLAC. Listen to a new performance from the detected notes. In the 29-second comparison, the takes at **7.38 s** and **14.76 s** use the same transcription. Listen for differences in accents and note releases.
- **Play a duet.** Choose whether the second part stops with you or takes a solo when you pause. Use wired headphones for live input. A long rest can trigger an unintended handoff.

The guitar system processes audio independently of the piano Transformer. On 30 GuitarSet recordings from one held-out player, Preview 4 achieved **93.82% note F1** in offline transcription. Each prediction could match one reference note of the same pitch with an onset within 50 ms. Quiet notes and dense strums can still cause errors, and live guitar-to-headphone latency has yet to be measured.

For V3 development, use the tagged source linked above. The [`guitar-studio/`](guitar-studio/) directory on `main` contains V1. The [audio-to-MIDI bridge](docs/guitar-input.md) is a separate input option for the piano model.

<a id="live-demo"></a>

## 现场演示 · Live Demo

[![Live MIDI performance with a MiniLab 3 keyboard and Logic Pro](docs/assets/live-midi-call-response-demo.jpg)](https://mickeywzt.github.io/real-time-midi-call-response/assets/live-midi-call-response-demo.mp4)

[Watch the 3:23 performance](https://mickeywzt.github.io/real-time-midi-call-response/assets/live-midi-call-response-demo.mp4) with the original local Live Studio, a MiniLab 3 MIDI keyboard and Logic Pro. The video shows a live session with that setup. It does not evaluate the current browser or guitar builds.

## 研究与复现 · Research

**[Adapting a Frozen Anticipatory Music Transformer for Turn-Based MIDI Call-and-Response](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)**

Wang Zitong and Hu Sitong · [Paper source](paper/) · [v1.2.0 release](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/v1.2.0) · [Archived software](https://doi.org/10.5281/zenodo.22241768)

The paper studies how to turn a frozen Anticipatory Music Transformer (AMT) into a MIDI partner. The system estimates when a phrase has ended, starts decoding before that decision is final, applies constraints to the reply and schedules playback. The published evaluation covers this frozen model. The adapted piano modes and the audio guitar system are later projects.

In the Call100 evaluation, enabling phrase controls raised mean structural compliance by **0.171642**. The motif baseline still scored higher. The study did not measure listener preference.

<a id="paper-summary"></a>
<details>
<summary><strong>Paper Summary</strong> · Call100 results, confidence intervals and limitations</summary>

- The harmonized Call100 comparison contains 27,000 trials. Raw A0 and controlled A6 came from the same seeded batch. Each candidate was re-scored by `structural_compliance_v1.1`.
- Controlled AMT improved mean structural compliance over raw AMT by `+0.171642`, 95% Call-cluster bootstrap CI `[0.157901, 0.185151]`. The motif baseline remains higher than controlled AMT by `0.020072`.
- In the matched-versus-mismatched feature audit, the controlled-minus-raw onset-profile association contrast is `+0.020016` (bank-rebuilding Call-jackknife CI `[0.006927, 0.033105]`), whereas the interval-2gram contrast is `-0.096715` (`[-0.113257, -0.080172]`). Equal-source jackknife analyses preserve both directions. These associations measure symbolic features and do not establish listening quality.
- Excluding off-diagonal responses from the focal Call's source cluster leaves the controlled-minus-raw directions unchanged (interval `-0.096742`, onset `+0.020266`, contour inconclusive).
- Across 63,000 A0–A6 ablation rows, the composite increased from `0.560968` to `0.732610` and the remaining-components score from `0.558971` to `0.676704`.
- A3 produced no empty outputs, so the A4 phrase-level motif fallback activated `0/9000` times and all A3/A4 responses were byte-identical. The `41.24%` value refers to event repair.
- In first-commit endpoint replay, adaptive MIDI-VAD reaches custom premature-sensitive first-commit score (PS-F1) `0.619` (95% CI `[0.523, 0.711]`) at the two-second deadline, compared with `0.500` (`[0.400, 0.590]`) for fixed 800 ms, with 34 versus 50 premature commits. PS-F1 uses `TP=success`, `FP=premature`, and `FN=premature+late+missed`. This custom metric differs from conventional event-detection F1. The final Note Off serves as a proxy for the endpoint.
- In commit-anchored scheduler replay, with a `150 ms` pre-commit overlap and an `80 ms` readiness target, the modeled first-generated-event readiness lower bound decreases from `101.543 ms` to `86.545 ms`. The Call-cluster mean reduction is `14.999 ms` (`[10.152, 20.494]`). Readiness-target misses decrease from `20.744%` to `5.244%`. The replay does not measure MIDI transmission, host receipt, or audio onset.
- No human-participant data are analyzed or reported. Legacy aggregate listening artifacts are excluded from the manuscript evidence package as documented in the [legacy notice](results/blind_listening_final/LEGACY_NOTICE.md).

The replay and structural tests do not establish universal endpoint accuracy, faster intrinsic AMT decoding, live co-performance usefulness or perceptual superiority.

</details>

<a id="quick-start"></a>
<details>
<summary><strong>Quick Start</strong> · Local MIDI studio and DAW routing</summary>

For a Windows collaborator setup, MIDI routing, model-file boundaries, and the shared-branch workflow, see [COLLABORATION_WINDOWS.md](COLLABORATION_WINDOWS.md).
For the optional macOS/Logic studio, see [MAC_DEMO.md](MAC_DEMO.md). Check the physical MIDI and DAW routing on your own system.

Python 3.12 is recommended on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create virtual MIDI ports such as `Python_IN` and `Python_OUT`, then run the local studio.

```powershell
python code/interface_backend.py --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser. Check the available MIDI ports before starting a session.

```powershell
python code/live_call_response.py --list-ports
```

Substitute your port names in this real-time AMT command.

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

<a id="reproducing-the-reported-summaries"></a>
<details>
<summary><strong>Reproducing the reported summaries</strong> · Evidence files and verification commands</summary>

The release includes summary tables and validation outputs so the headline numbers can be checked without downloading model weights or raw generated MIDI.

The [legacy notice](results/call100_objective_search/LEGACY_NOTICE.md) documents the v1.0.0 labeling error and the original files retained for audit. Manuscript claims use the harmonized files below.

The following files contain the inputs, results and audit records.

- [`results/call100_harmonized_evaluation/harmonized_trial_metrics.csv`](results/call100_harmonized_evaluation/harmonized_trial_metrics.csv)
- [`results/paper_clustered_statistics/candidate_clustered_comparisons.csv`](results/paper_clustered_statistics/candidate_clustered_comparisons.csv)
- [`results/paper_clustered_statistics/ablation_clustered_stepwise.csv`](results/paper_clustered_statistics/ablation_clustered_stepwise.csv)
- [`results/paper_clustered_statistics/latency_clustered_comparisons.csv`](results/paper_clustered_statistics/latency_clustered_comparisons.csv)
- [`results/call100_harmonized_evaluation/score_spec.json`](results/call100_harmonized_evaluation/score_spec.json)
- [`results/evaluation_integrity_audit/integrity_report.md`](results/evaluation_integrity_audit/integrity_report.md)
- [`results/evaluation_integrity_audit/runtime_revalidation_20260816.json`](results/evaluation_integrity_audit/runtime_revalidation_20260816.json)
- [`results/endpoint_benchmark_call100/endpoint_condition_summary.csv`](results/endpoint_benchmark_call100/endpoint_condition_summary.csv)
- [`results/call100_ablation_latency/ablation_trial_metrics.csv`](results/call100_ablation_latency/ablation_trial_metrics.csv)
- [`results/call100_ablation_latency/latency_log_all_trials.csv`](results/call100_ablation_latency/latency_log_all_trials.csv)
- [`results/call100_ablation_latency/latency_summary_by_condition.csv`](results/call100_ablation_latency/latency_summary_by_condition.csv)
- [`results/call100_ablation_latency/preload_on_off_comparison.csv`](results/call100_ablation_latency/preload_on_off_comparison.csv)
- [`results/call100_ablation_latency/ablation_validation_summary.json`](results/call100_ablation_latency/ablation_validation_summary.json)
- [`results/call_response_association/candidate_association_summary.csv`](results/call_response_association/candidate_association_summary.csv)
- [`results/call_response_association/candidate_association_comparisons.csv`](results/call_response_association/candidate_association_comparisons.csv)
- [`results/call_response_association/provenance.json`](results/call_response_association/provenance.json)
- [`results/call_response_association/source_excluded_mismatch_sensitivity.csv`](results/call_response_association/source_excluded_mismatch_sensitivity.csv)
- [`results/paper_clustered_statistics/report.md`](results/paper_clustered_statistics/report.md)
- [`results/call100_ablation_latency/scheduler_replay_provenance.json`](results/call100_ablation_latency/scheduler_replay_provenance.json)
- [`results/blind_listening_final/LEGACY_NOTICE.md`](results/blind_listening_final/LEGACY_NOTICE.md)
- [`results/call100_dataset/call100_manifest_public.csv`](results/call100_dataset/call100_manifest_public.csv)

Use these commands to check the analysis tools and run the targeted tests.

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

With the optional live-studio dependencies installed, run the full regression suite.

```powershell
python -m unittest discover -s code -p 'test_*.py'
```

Full regeneration requires third-party model weights and the Call100 MIDI inputs. Generated responses and model caches are excluded from the DOI archive.

### Lightweight verification

These checks run without model weights, MIDI hardware or raw outputs.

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

GitHub Actions runs the same syntax, CLI, and regression checks on pushes and pull requests.

</details>

<a id="repository-layout"></a>
<details>
<summary><strong>Repository layout</strong> · Where the player, paper and experiments live</summary>

| Location | Contents |
| --- | --- |
| [`live-ui/`](live-ui/) and [`docs/live-ui/`](docs/live-ui/) | Piano application source and the browser build served by [GitHub Pages](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/). |
| [Guitar V3 source at Preview 4](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3) | Audio transcription, rendering, live duet code and model files. |
| [`code/`](code/) | MIDI engine, endpoint detection, playback scheduler, studio backend and evaluation scripts. |
| [`models/`](models/) | Piano training code, model descriptions and download instructions. |
| [`paper/`](paper/) and [`results/`](results/) | Paper PDF, LaTeX, Call100 results, statistical analyses and audit records. |
| [`docs/`](docs/) | The [project website](https://mickeywzt.github.io/real-time-midi-call-response/) and static assets. |

The v1.2.0 paper archive excludes model checkpoints, DAWs, sample libraries, generated MIDI batches, raw runs, participant-level data and credentials. Later releases package selected runtime assets under their own terms. AMT Small is a separate download.

</details>

## Citation

For the frozen-AMT study, cite the archived software version below. [CITATION.cff](CITATION.cff) provides machine-readable metadata. [10.5281/zenodo.20838083](https://doi.org/10.5281/zenodo.20838083) identifies the series across versions.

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

## License

The project's code and documentation use the [MIT License](LICENSE). Third-party models, datasets, audio assets and software keep their own terms. The MAESTRO-based piano adaptations carry **CC BY-NC-SA 4.0** terms.

[Piano model notices](docs/live-ui/model/Piano-NOTICE.txt) · [Piano samples](docs/live-ui/piano/grand/credits.txt) · [Guitar credits](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/credits-07.txt) · [Third-party notices](THIRD_PARTY.md)
