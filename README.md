# Music Dialogue

**Real-time AI improvisation for piano and guitar**

[中文](README.zh-CN.md) · [Product website](https://mickeywzt.github.io/real-time-midi-call-response/) · [Piano Studio 1.1](https://music-dialogue-studio.hstonell709.workers.dev) · [Original piano](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/) · [Download Guitar](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) · [Technical documentation](RESEARCH.md)

## 01 Overview

Music Dialogue listens to what you play and responds in real time. You choose the melody, rhythm and phrasing. The system uses what it hears to decide when to join in, what to play and when to give you back the lead.

### Piano

Play a phrase on a MIDI keyboard. The system estimates when the phrase ends and generates a reply based on its melody, rhythm and harmony. Pick up an idea from the reply to start your next phrase.

The browser piano offers four modes that share one AMT Small base model.

| Mode | Description |
| --- | --- |
| Custom | The default mode, fine-tuned further on paired piano calls and responses |
| CRD · V9 | Trained on annotated musical exchanges and excerpts from live piano performances |
| Jazz | A mode for jazz improvisation |
| Original | The original AMT model for comparison |

### Guitar

Music Dialogue takes audio directly from a standard electric guitar. No MIDI guitar or separate pickup for each string is required. The system continuously analyzes your playing and controls a second, virtual guitar.

- **Play together.** Strum chords and the second guitar can add a melody. Switch to a solo and it can move into the lower register to accompany you.
- **Stop together.** The second guitar stops when you do.
- **Trade solos.** Pause for about two seconds to hand over the lead. Play again whenever you want to rejoin. A long rest can trigger an unintended handoff.
- **Transcribe and replay.** Import a solo recording to identify individual notes and hear the system play the resulting score.

## 02 Architecture

| Component | Piano | Guitar |
| --- | --- | --- |
| Input | MIDI notes | Raw audio |
| Core network | Transformer | Unidirectional GRU |
| Main task | Interpret a phrase and generate a reply | Analyze audio and make live playing decisions |
| Interaction | Take turns | Play together or take turns |
| Current version | Custom / CRD · V9 | V3 Preview 4 |
| Runtime | Local inference in the browser | Local desktop application |

The piano system needs to generate a musically related reply. The guitar system also has to identify what the player is doing from a continuous audio signal, distinguish lead from accompaniment and join in on time.

## 03 Piano development

### Stage 1 · External controls around a frozen model

The first study kept all weights of the Anticipatory Music Transformer (AMT Small) fixed. Software around the model handled four tasks.

- Estimate the end of a phrase from the player's pace.
- Start generating a possible reply during a pause.
- Constrain the range, length and structure of the reply.
- Coordinate generation with playback.

If the player continued, the system discarded the candidate and kept listening. This work formed the basis of the [original paper](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf).

### Stage 2 · CRD and LoRA fine-tuning

External controls shaped what the system could play and when it could enter. To teach the model how a response relates to a call, we introduced human-annotated pairs from the [Call-Response Dataset (CRD)](https://github.com/hu-music/Call-Response).

Low-rank adaptation (LoRA) keeps the base weights fixed and trains a small set of additional parameters called an adapter. By V6, the training material had expanded from single melodies to exchanges with accompaniment, preserving simultaneous notes, their individual durations and overlaps between parts.

### Stage 3 · V7 and recorded piano performances

V7 built on V6 with performances from [MAESTRO](https://magenta.tensorflow.org/datasets/maestro). We used adjacent excerpts from the same pianist's performance as examples of musical continuation. The pianist had played them as one continuous passage without labeling them as calls and responses.

| Training stage | Examples | Objective |
| --- | ---: | --- |
| 1 · Response generation | 6,107 | Learn how to continue a phrase |
| 2 · Response preference | 1,664 pairs | Compare reference replies with synthetic copies to discourage verbatim repetition |
| 3 · Timing adaptation | 1,120 pairs | Compare examples with and without timing perturbations to accommodate variations in human playing |

Software constructed the comparisons for the last two stages. Training used no listener ratings.

### Stage 4 · V8 and local model loading

V8 kept the V7 generation model and performance settings. The launcher gained the ability to locate, verify and reuse a cached copy of the base model.

### Stage 5 · V9 and separate adapters for short and long phrases

In testing, a model optimized for long phrases sometimes dropped the accompaniment or upper voice when answering short phrases. V9 kept the existing short-phrase adapter and trained a separate adapter for longer calls.

The player rounds the input duration to the nearest 10 ms. Calls under four seconds use the short adapter. Calls of four seconds or more use the long adapter.

Training the long adapter involved another 2,040 training pairs and 1,280 preference comparisons. V9 also updated how the system handles note velocity and pauses.

### Stage 6 · Custom mode

Starting from V9, we fine-tuned both adapters separately on paired piano exchanges. Custom mode uses the same duration threshold and is the default in the browser piano.

## 04 Guitar development

### V1 · Trading phrases from audio

A standard guitar produces a continuous audio signal. V1 detected plucks, grouped notes a few milliseconds apart into a single strum and rearranged sounds from the recording to create a reply. The player and the system took turns.

### V3 Previews 1–2 · Playing together in real time

V3 introduced simultaneous playing. A unidirectional gated recurrent unit (GRU) network analyzes the guitarist's input and the audio the system has already played to anticipate what to play next.

| Parameter | Value |
| --- | ---: |
| Interaction network parameters | 211,010 |
| GuitarSet training pairs | 100 |
| GuitarDuets training pairs | 21 |
| Duration of paired training data | About 98 minutes |
| Audio block duration | 40 ms |
| Prediction window | 40–120 ms ahead |

The system combines network predictions with rhythm, harmony and guitar fingering constraints to choose the timing, pitch, strength and duration of the next note. Preview 2 also adjusted the playback mix.

### V3 Preview 3 · Controlling expression

Learning from demonstrations gave the second guitar finer control over note density, dynamics and sustain. This stage explored when to join in and when to leave space for the live player.

### V3 Preview 4 · Trading solos and transcribing recordings

The latest public preview includes stopping together, trading solos, automatic transcription and replay. Playing the same score through renderers 06 and 07 also lets us evaluate performance independently of note recognition.

## 05 Experiments and evaluation

### Piano

| Test | Baseline | Updated system |
| --- | ---: | ---: |
| Premature phrase endings | Fixed 800 ms wait, 50 / 100 | Adaptive wait, 34 / 100 |
| Median response time | V8, 1,088 ms | V9, 607 ms |

The first test replayed the same 100 MIDI phrases. The second used simulated MIDI in Edge on one computer, with 18 runs per version. We measured from the final key release to the first Web Audio playback call. This excludes initial model loading, physical MIDI input, the audio interface and speakers. The test did not cover the current Custom mode.

### Guitar

| Offline transcription test | Result |
| --- | ---: |
| Recordings | 30 |
| Annotated notes | 2,179 |
| Matched notes | 2,036 |
| Missed notes | 143 |
| Extra notes | 125 |
| **Note F1** | **93.82%** |

All recordings came from one GuitarSet player held out of training. Each prediction could match one annotated note with the same pitch and an onset within 50 ms.

When renderers 06 and 07 played the same scores, mean loudness error during active audio fell from 6.43 dB to 6.05 dB. It improved on 27 recordings and worsened on three.

**40 ms is the audio block duration.** We have yet to measure end-to-end latency from a physical guitar to the headphones. The 93.82% F1 score measures offline note recognition alone. It cannot establish duet timing or listener preference.

## 06 Setup and downloads

| Product | Platform | Access |
| --- | --- | --- |
| Piano Studio 1.1 | Browser | [Open studio](https://music-dialogue-studio.hstonell709.workers.dev/studio) · [My library](https://music-dialogue-studio.hstonell709.workers.dev/studio?open=library) |
| Piano Studio 1.0 | Browser | [Earlier library with ChatGPT sign-in](https://music-dialogue-piano.hstonell709.chatgpt.site/studio?open=library) |
| Original piano | Browser | [Play online](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/) |
| Guitar V3 Preview 4 | Windows x64 | [Download](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) |
| Guitar V3 Preview 2 | macOS, Apple silicon and Intel | [Download the earlier duet player](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2) |

The piano needs the AMT Small base model, about 512 MB. Open **Settings** in the top right and choose **Download 512 MB** or use **Open file** to select a local `pytorch_model.bin`. The model runs on your device in both versions.

In **Piano Studio 1.1**, play as a guest and choose **Save** to download both parts as MIDI. To keep a take across devices, sign in with Google, create your profile and choose **Save privately**. Only that action uploads the performance and its settings. Open **My library** to replay, rename, favorite, export or delete a take. [Privacy and credits](https://music-dialogue-studio.hstonell709.workers.dev/privacy)

If you see **Piano only**, the AI model has yet to load. Once it loads, press **Demo** to hear a preset phrase in blue and a freshly generated reply in red. To play your own phrase, press **Start**, wait for **Listening**, play a MIDI or computer keyboard and release all keys to hear the answer.

The Windows launcher for Guitar Preview 4 is unsigned. Connect an audio interface and wired headphones, then press **4** to run the self-test. Select your interface with **8**. Choose **5** to stop together or **6** to trade solos, then press **1** to open the device. From the main menu, **1** imports a solo WAV or FLAC recording.

## 07 Source and research

[Piano Studio 1.1 source and sign-in setup](piano-studio/) · [Original piano source](live-ui/) · [Model training and reproduction](models/piano-training/README.md) · [Piano evaluation](results/piano-dialogue/README.md) · [Guitar V3 source](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3) · [Technical documentation](RESEARCH.md)

The `guitar-studio/` directory on the main branch contains V1. For V3, use the Preview 4 source link above.

Code and documentation use the [MIT License](LICENSE). The piano adapters trained on MAESTRO carry CC BY-NC-SA 4.0 terms. See the [third-party notices](THIRD_PARTY.md) for other models, recordings and instrument samples.
