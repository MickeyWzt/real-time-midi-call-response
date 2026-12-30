# Listening guide · 试听指南

[Music Dialogue](README.md) · [中文首页](README.zh-CN.md) · [Experiments](RESEARCH.md)

## Keyboard performances · 键盘实演

All three recordings use MIDI input and instruments in Logic Pro. Listen to how the performer picks up an idea from the reply. You can also [watch the performances on the product website](https://mickeywzt.github.io/real-time-midi-call-response/#demos).

| Performance | A detail to follow |
| --- | --- |
| [Piano · 1:37](https://youtu.be/P7T7Sh9p-Q0) | Follow the first note of each reply and the pianist’s next entrance. |
| [Electronic · 1:36](https://youtu.be/wkAhyt5hyMg) | Listen for a repeated rhythm as the parts trade phrases. |
| [Ethereal · 2:36](https://youtu.be/h6QqAbSacx8) | Notice how a lingering sound can fill the gap before the next phrase. |
| [Reconstructed code overlay](https://youtu.be/iJXob3uRG1c) | Watch a visual explanation synchronized with the performance. The code is reconstructed for the demonstration. |

**[Keyboard audio · 2:51](https://mickeywzt.github.io/real-time-midi-call-response/#keyboard-recording)** · [MP3](https://mickeywzt.github.io/real-time-midi-call-response/assets/session.mp3)

Listen without a video. Follow the spaces between phrases, then [adjust reply timing](https://mickeywzt.github.io/real-time-midi-call-response/#try-timing) in the separate Piano examples. The [piano roll](https://mickeywzt.github.io/real-time-midi-call-response/#playground) shows approximate note positions reconstructed from two exchanges. Blue notes belong to the performer and red notes to the AI.

先听键盘录音，留意每一句之间的空隙。再打开产品网站里的钢琴问答演示，把回答的位置前后移动，听节奏在哪里被打断，什么时候又衔接起来。互动演示使用单独的钢琴录像片段。

## Piano · 同一句换一个模型

**[Try the current browser piano](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/)**  
After loading the model, press **Demo**. The four blue bars are the same each time. The selected model generates the red part. Switch from **Custom** to **Original** and listen for a rhythm or a chord that survives the change.

蓝色乐句是预先写好的，红色回答由所选模型生成。切换模型可以重答同一句。想把一个细节听清楚，点 **Loop reply**，它会重复刚才的回答。

### [Download the piano listening pack · 钢琴离线对听包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/piano-listening.zip)

| After unzipping | What to listen for |
| --- | --- |
| `v7/listen.html` | **V6 / V7.** Compare a two-hand texture, a melody over chords, a one-key rhythm and an arpeggio. Each input comes first. The two replies follow in randomized order with inference waits removed. |
| `v9/listen.html` | **V8 / V9.** Follow the low part in a long phrase. In the shorter example, listen for the melody above the accompaniment. |
| `v9/live-v9.wav` | One simulated MIDI run on a local machine. The gap before the response includes the wait during that run. |
| `short/` | Two clips. Each plays the input, V8, V9 and an unreleased long-phrase candidate, in that order. |

想听双手声部是否保留下来，先打开 V7 对听页。想听旋律和伴奏的力度关系，打开 V9 对听页。想感受回答前要等多久，单独听 `live-v9.wav`。这一次模拟输入的等待时间不能代表所有设备。

## Guitar V3 · 谁接手，谁留白？

[Play three examples in your browser · 在线试听三组吉他合奏](https://mickeywzt.github.io/real-time-midi-call-response/#guitar)

**[Preview 4 · Open the release and choose the HTML or WAV](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4)**

### Nine comparisons · 九组对听

Download the HTML file and open it locally. Switch tracks at the same timestamp to compare the handoff without losing your place.

| Group | What changes |
| --- | --- |
| **7–9** | Two versions accompany the same recorded human track. Listen through the rest and the return. These are software replays of duet or handoff behavior. |
| **1–5** | A solo guitarist and the corresponding tempo/key combinations were held out of training. Switch between the recording, A, B and a guided take. |
| **6** | A solo from the validation set. Compare the two independent performances with the guided one. |

想听合奏，直接跳到第 7–9 组。尤其留意真人开始下一句时，第二把吉他是继续弹、停下来，还是给旋律让出空间。第 1–6 组适合比较同一份谱的不同弹法。

### Four takes of one phrase · 29 秒重弹对照

| Start | What the performer has |
| --- | --- |
| 0.00 s | The original microphone recording from GuitarSet. |
| 7.38 s | Version 06 plays the automatically transcribed notes. |
| 14.76 s | Version 07 plays the same transcription. |
| 22.14 s | Version 07 also receives expression data from the original performance. |

Compare the two middle takes. Listen to the accents, repeated plucks and the way a note ends. The final take is a guided exercise.

中间两遍只有同一份自动扒出的谱。最后一遍还参考了原录音里每个音的强弱和音高变化，适合听系统怎样模仿一次指定演奏。

[Preview 4 instructions](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/PREVIEW-4.md) · [Recording sources and credits](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/credits-07.txt)

## Earlier guitar demos · 早期演示

### One opening, three choices

In the [Preview 2 listening pack](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2), open `index.html`, choose **example 5** and start at **0:08**. All three tracks share their first ten seconds. At **0:10** the player keeps strumming, starts a melody or stops. Listen to the second guitar across the three versions.

第五组最适合听交互。三段录音开头完全相同。从第十秒开始，真人分别继续弹和弦、改弹旋律、停下来。每次只听第二把吉他，比较它接下来的选择。

### More recordings

| Release | Examples |
| --- | --- |
| [Preview 3 · 16 s](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.3) | Compare two passes over the same guitar recording, before and after changes to note density, attack and decay. |
| [Preview 2 · 49 s and 24 s](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2) | The longer stream replay changes roles around 11, 23 and 34 seconds. The shorter classical duet adds a generated part to one continuous human recording. The release also contains the six-group listening pack. |
| [Preview 1](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.1) | Earlier channel mix of the duet examples. Preview 2 puts the complete mix in both ears. |
| [Audio-to-MIDI bridge](docs/guitar-input.md) | Hear the [original call](examples/guitar/call.wav), [a reply with the same guitar sound · 6.6 s](examples/guitar/same-guitar.wav) and [an earlier piano reply](examples/guitar/dialogue.wav). This separate project sends guitar notes to the piano engine. |
| [Guitar Studio V1](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v1) | [Acoustic modes](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/acoustic-modes.wav) · [Melody modes](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/melody-modes.wav) · [Version comparison](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/acoustic-compare.wav) · [Strumming](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/groove.wav) · [Effects](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/pedals.wav) |

The examples illustrate specific behaviors. No listener preference ranking is inferred from them.
