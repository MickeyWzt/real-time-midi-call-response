# Music Dialogue

[English](README.md) · [项目网站](https://mickeywzt.github.io/real-time-midi-call-response/?lang=zh) · [胡思同的个人作品集](https://stone-hu-music-design.hstonell709.chatgpt.site/music-dialogue) · [论文](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)

**Music Dialogue 是一个能和你一起即兴演奏的 AI 乐手。** 你在 MIDI 键盘上弹一句，它接一句。听到回答里有意思的节奏，你可以顺着它开始下一句。换成吉他，你们可以同时演奏，也可以轮流担任主奏。

**[在线弹钢琴](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/)** · **[听键盘录音 · 2 分 51 秒](https://mickeywzt.github.io/real-time-midi-call-response/?lang=zh#keyboard)** · **[吉他 V3 试听与下载](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4)**

<a id="live-demo"></a>

## 三段演奏，三种音色

| [![Piano](docs/assets/piano.jpg)](https://youtu.be/P7T7Sh9p-Q0) | [![Electronic](docs/assets/electronic.jpg)](https://youtu.be/wkAhyt5hyMg) | [![Ethereal](docs/assets/ethereal.jpg)](https://youtu.be/h6QqAbSacx8) |
| --- | --- | --- |
| [Piano · 1:37](https://youtu.be/P7T7Sh9p-Q0) | [Electronic · 1:36](https://youtu.be/wkAhyt5hyMg) | [Ethereal · 2:36](https://youtu.be/h6QqAbSacx8) |

三段演示都由胡思同用 MIDI 键盘演奏，在 Logic Pro 中选用不同的乐器和效果。可以留意琴手听完 AI 的回答，下一句是怎么变的。

在[个人网站的互动演示](https://stone-hu-music-design.hstonell709.chatgpt.site/music-dialogue#try-timing)里，你可以把录好的回答提前或推迟，听两边从重叠到留白的变化。[代码演示版](https://youtu.be/iJXob3uRG1c)用了跟随演奏进度重建的代码画面，帮助理解系统如何接句。

## 钢琴｜同一句旋律，四种回答

左手按住一个和弦，右手弹一小段旋律，然后双手松开。等 AI 弹完，换一个模型，再听一次。它接住的是右手的旋律、刚才的节奏，还是左手的和声？

1. 打开 [Music Dialogue Live](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/)，在 **Settings** 中点 **Download 512 MB**。如果已有模型，点 **Open file** 选择 `pytorch_model.bin`。四种模式共用一份 AMT Small 底模。
2. 可以用 MIDI 键盘或电脑键盘演奏，也可以直接点 **Demo**。蓝色是预设的四小节乐句，红色是当前模型现场生成的回答。
3. 在左上角切换 **特调版**（默认）、**CRD · V9**、**Jazz** 和 **Original**。系统会保留上一句和随机种子，让新模型回答同一句。点 **Loop reply** 可以反复听已经生成的回答。

想先听效果，可以[下载钢琴对听包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/piano-listening.zip)，解压后打开 `v9/listen.html`。听这些录音不用下载模型。

## 吉他｜这一段谁来主奏？

先扫几小节和弦，再换成单音旋律，听听第二把吉他会不会给你的旋律留出空间。选 **跟停**，你停，它也停。选 **接力**，你停约两秒，让它接一段独奏，然后再弹回来。如果一段休止比较长，它也可能误以为该接手了。

打开 [Guitar V3 Preview 4 发布页](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4)，按想体验的内容选择文件。

| 想听或想试的内容 | 怎么打开 |
| --- | --- |
| 两把吉他怎样交接 | 下载 **HTML**，用浏览器打开，先听 **第 7–9 组**。这三组用录好的真人声部做软件回放。 |
| 同一份谱能弹出哪些差别 | 打开 **29 秒 WAV**。从 **7.38 秒** 和 **14.76 秒** 开始的两遍用了同一份谱，适合比较重音和收音。 |
| 接上自己的吉他 | 在 **Windows x64** 上解压 **137 MB** 未签名便携包，打开启动器后按 **4** 自检。连接声卡、戴上有线耳机，按 **5** 跟停或按 **6** 接力。 |

还可以导入一段单人吉他录音（WAV 或 FLAC），让系统自动扒谱，再按谱弹一遍。**macOS** 用户可下载适用于 Apple 芯片和 Intel 的 [Preview 2](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2)，使用较早的合奏版。目前 Preview 4 只提供 Windows 便携包。

[全部试听与听法](LISTENING.md) · [钢琴运行说明](live-ui/README.md) · [吉他操作与测试](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/PREVIEW-4.md)

## 两种乐器分别怎样工作？

**钢琴接收 MIDI 音符。** 系统根据按键和松键判断乐句何时结束，用 Anticipatory Music Transformer（AMT）生成回答，再安排播放。后续版本用 LoRA 微调模型。CRD 提供标注好的音乐问答，MAESTRO 提供真人钢琴演奏中前后相连的乐句。

**吉他直接接收音频。** 系统每 40 毫秒处理一块声音。单向 GRU 网络分析你和 AI 已经弹过的内容，系统再结合节奏与乐句，决定下一次什么时候拨弦、弹哪个音、用多大力度。40 毫秒是音频分块长度，从拨弦到耳机出声的总延迟还需要实测。

[训练过程与实验结果](RESEARCH.md) · [钢琴源码](live-ui/) · [吉他 V3 源码](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3)

## 研究与论文

**[Adapting a Frozen Anticipatory Music Transformer for Turn-Based MIDI Call-and-Response](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)**  
Wang Zitong 和 Hu Sitong · [归档软件 v1.2.0](https://doi.org/10.5281/zenodo.22241768)

如果保持模型参数不变，仅靠判断乐句边界、约束生成内容和安排播放时间，能在多大程度上控制 AI 的回答？

用同样的 100 条 MIDI 乐句回放测试时，固定等 800 毫秒会有 **50 次**过早判停。改为跟随演奏速度调整等待时间后，过早判停降到 **34 次**。另一项实验中，加入乐句控制后，平均结构得分从 **0.561 提高到 0.733**，基于音乐动机的规则方法得分为 0.753。结构得分不能说明听众更喜欢哪种回答。

钢琴微调版和吉他系统是后续工作。[查看各自的测试条件、局限和复现步骤](RESEARCH.md)。

## 引用与许可

引用原始研究时请使用 [CITATION.cff](CITATION.cff)。项目代码和文档采用 [MIT 许可](LICENSE)。使用 MAESTRO 训练的钢琴适配器遵循 **CC BY-NC-SA 4.0**。其他模型、录音与乐器采样各自保留原有授权条件。

[钢琴模型](docs/live-ui/model/Piano-NOTICE.txt) · [钢琴采样](docs/live-ui/piano/grand/credits.txt) · [吉他素材](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/credits-07.txt) · [第三方声明](THIRD_PARTY.md)
