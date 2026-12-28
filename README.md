# Music Dialogue

[中文](README.zh-CN.md) · [Project website](https://mickeywzt.github.io/real-time-midi-call-response/) · [Stone Hu’s portfolio](https://stone-hu-music-design.hstonell709.chatgpt.site/music-dialogue) · [Paper](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)

**Music Dialogue is an AI partner for live improvisation.** Play a phrase on a MIDI keyboard and listen to the answer. Pick a rhythm from that answer and use it to start your next phrase. On guitar, you can play at the same time and trade the lead.

**[Play the browser piano](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/)** · **[Listen to the keyboard recording · 2:51](https://mickeywzt.github.io/real-time-midi-call-response/#keyboard)** · **[Guitar V3 samples and downloads](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4)**

<a id="live-demo"></a>

## Three performances, three sounds

| [![Piano](docs/assets/piano.jpg)](https://youtu.be/P7T7Sh9p-Q0) | [![Electronic](docs/assets/electronic.jpg)](https://youtu.be/wkAhyt5hyMg) | [![Ethereal](docs/assets/ethereal.jpg)](https://youtu.be/h6QqAbSacx8) |
| --- | --- | --- |
| [Piano · 1:37](https://youtu.be/P7T7Sh9p-Q0) | [Electronic · 1:36](https://youtu.be/wkAhyt5hyMg) | [Ethereal · 2:36](https://youtu.be/h6QqAbSacx8) |

Stone Hu plays a MIDI keyboard in all three sessions. Logic Pro gives each performance a different sound. Listen for the moment a reply changes what the pianist plays next.

[Move a reply earlier or later](https://stone-hu-music-design.hstonell709.chatgpt.site/music-dialogue#try-timing) in the recorded examples. Hear where the parts overlap and where a pause starts to feel too long. The [code walkthrough](https://youtu.be/iJXob3uRG1c) uses a reconstructed overlay to illustrate how the system works.

## Piano · One phrase, four replies

Hold a chord with your left hand and play a short melody with your right. Release the keys. When the answer ends, switch models. Does the new answer pick up the melody, the rhythm or the chord underneath?

1. Open [Music Dialogue Live](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/). In **Settings**, choose **Download 512 MB** or use **Open file** to load an existing `pytorch_model.bin`. All four modes share this AMT Small checkpoint.
2. Play a MIDI keyboard, use your computer keyboard or press **Demo**. Demo plays a four-bar example in blue. The selected model generates the reply in red.
3. Use the top-left menu to switch between **特调版** (default), **CRD · V9**, **Jazz** and **Original**. The player keeps your phrase and the random seed. **Loop reply** repeats the answer you just heard.

Prefer to listen first? [Download the piano comparisons](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/piano-listening.zip) and open `v9/listen.html`. No model download is needed for these recordings.

## Guitar · Who takes the lead?

Strum a few chords, then switch to single notes. Listen for the second guitar to make room for your melody. In **跟停**, both parts stop together. In **接力**, pause for about two seconds to hand over the solo, then play your way back in. A long rest can trigger a handoff you didn't intend.

[Open Guitar V3 Preview 4](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) and choose what you want to try.

| To hear or play | Choose |
| --- | --- |
| Two guitars trading parts | Download the **HTML** file and open examples **7–9**. These are software replays with a recorded guitar part. |
| The same notes played two ways | Open the **29-second WAV**. Compare the accents and note endings at **7.38 s** and **14.76 s**. Both takes use the same transcription. |
| Your own guitar | On **Windows x64**, extract the unsigned **137 MB ZIP** and run self-test **4**. Connect an audio interface and wired headphones. Choose **5** to stop together or **6** to trade solos. |

You can also import a solo WAV or FLAC to transcribe and replay it. For **macOS**, [Preview 2](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2) offers the earlier duet player for Apple silicon and Intel. Preview 4 is packaged for Windows only.

[All listening examples](LISTENING.md) · [Piano setup](live-ui/README.md) · [Guitar setup and tests](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/PREVIEW-4.md)

## How the two instruments work

**The piano player** receives MIDI notes. The system estimates when your phrase ends, generates an answer with the Anticipatory Music Transformer (AMT) and schedules playback. Later versions use LoRA adapters trained on annotated exchanges from CRD and consecutive performance excerpts from MAESTRO.

**Guitar** works directly with audio. Every 40 ms, a unidirectional gated recurrent unit (GRU) network processes what you and the second guitar have already played. The system uses its predictions to choose when to come in, which notes to play and how hard to pluck. We have yet to measure the full delay from a physical guitar to the headphones.

[Training and evaluation](RESEARCH.md) · [Piano source](live-ui/) · [Guitar V3 source](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3)

## Research

**[Adapting a Frozen Anticipatory Music Transformer for Turn-Based MIDI Call-and-Response](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)**  
Wang Zitong and Hu Sitong · [Archived software v1.2.0](https://doi.org/10.5281/zenodo.22241768)

Can a frozen model trade phrases with a musician? In a replay of 100 MIDI phrases, adjusting the wait to the player’s pace reduced premature decisions from **50 to 34** compared with a fixed 800 ms wait. On a separate structural test, phrase controls raised the mean score from **0.561 to 0.733**. A rule-based motif baseline scored 0.753. These scores measure musical structure. The study did not ask listeners which replies they preferred.

The adapted piano modes and guitar system came later. [See their separate tests, limitations and reproduction instructions](RESEARCH.md).

## Citation and terms

Use [CITATION.cff](CITATION.cff) to cite the frozen-AMT study. Code and documentation use the [MIT License](LICENSE). The MAESTRO-based piano adaptations carry **CC BY-NC-SA 4.0** terms. Models, recordings and instrument samples retain their own licenses.

[Piano models](docs/live-ui/model/Piano-NOTICE.txt) · [Piano samples](docs/live-ui/piano/grand/credits.txt) · [Guitar credits](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/credits-07.txt) · [Third-party notices](THIRD_PARTY.md)
