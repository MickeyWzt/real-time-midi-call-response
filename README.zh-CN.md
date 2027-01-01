# Music Dialogue

**面向钢琴与吉他的实时 AI 即兴演奏系统**

[English](README.md) · [产品网站](https://mickeywzt.github.io/real-time-midi-call-response/) · [钢琴工作室 1.1](https://music-dialogue-studio.hstonell709.workers.dev) · [原版在线钢琴](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/) · [吉他版本下载](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) · [技术文档](RESEARCH.zh-CN.md)

## 01 产品介绍

Music Dialogue 能够听取演奏者的音乐输入，并实时生成音乐回应。演奏者可以自由决定旋律、节奏和演奏方式。系统根据刚刚听到的音乐，判断何时加入、演奏什么，以及何时将主导权交还给演奏者。

### Piano｜钢琴

通过 MIDI 键盘弹一段乐句。系统判断乐句何时结束，根据其中的旋律、节奏与和声生成下一句。你可以接着回应 AI，让即兴对话继续下去。

在线钢琴提供四种模式，共用一份 AMT Small 基础模型。

| 模式 | 说明 |
| --- | --- |
| 特调版（Custom） | 当前默认版本，使用配对的钢琴问答示范进一步微调 |
| CRD · V9 | 使用音乐问答数据和真人钢琴演奏数据训练 |
| Jazz | 面向爵士音乐风格 |
| Original | 保留原始 AMT 模型，便于比较 |

### Guitar｜吉他

吉他版本直接接收普通电吉他的音频信号，无需 MIDI 吉他或专用分弦拾音器。系统在演奏过程中持续分析输入，控制第二把虚拟吉他的演奏。

- **实时合奏**。你扫和弦时，AI 可以加入旋律。你开始独奏时，AI 可以转到低音区为你伴奏。
- **跟随停止**。你停下演奏后，AI 随之停止。
- **接力独奏**。停顿约两秒后，AI 接过主奏。你可以随时重新加入。较长的休止有时会误触发接力。
- **自动扒谱与重弹**。系统从吉他独奏录音中识别音符，再根据识别出的乐谱重新演奏。

## 02 技术架构

| 项目 | 钢琴 | 吉他 |
| --- | --- | --- |
| 输入 | MIDI 音符 | 原始音频 |
| 核心网络 | Transformer | 单向 GRU |
| 主要任务 | 乐句理解与生成 | 音频分析与实时演奏决策 |
| 交互方式 | 轮流演奏 | 同时合奏与轮流演奏 |
| 当前版本 | 特调版 / CRD · V9 | V3 Preview 4 |
| 运行环境 | 浏览器本地推理 | 本地桌面程序 |

钢琴系统的核心问题是如何生成与前一句音乐相关的回答。吉他系统还需要从连续音频中识别演奏内容、区分主奏与伴奏，并及时加入合奏。

## 03 钢琴技术迭代

### 第一阶段｜冻结模型与外部控制

最初的研究采用 Anticipatory Music Transformer（AMT Small），保持原始模型的全部权重不变。模型外部的程序负责四项工作。

- 根据演奏速度动态判断乐句结束位置。
- 在演奏者停顿时提前生成候选回答。
- 约束回答的音域、长度和结构。
- 协调模型生成与实际播放的时间。

如果演奏者继续弹奏，系统会放弃候选回答，继续接收输入。这一阶段构成了[第一篇研究论文](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)的主要内容。

### 第二阶段｜CRD 与 LoRA 微调

外部控制能够改变回答的范围和时机，但原始模型的训练目标没有改变。为让模型学习音乐问答，项目引入了 [Call-Response Dataset（CRD）](https://github.com/hu-music/Call-Response) 中经过人工标注的成对乐句。

低秩适配（LoRA）保留原始模型权重，只训练少量新增参数。这些参数组成的适配器学习输入乐句与回答之间的关系。到 V6，训练材料从单旋律问答扩展到带伴奏的多声部演奏，保留同时发声的音符、各自的时值和声部之间的重叠。

### 第三阶段｜V7 与真人钢琴演奏数据

V7 在 V6 的基础上引入 [MAESTRO](https://magenta.tensorflow.org/datasets/maestro) 真人钢琴演奏数据集。系统从演奏中提取前后相邻的片段，作为音乐接续示例。这些片段由同一位琴手连续演奏，未经人工问答标注。

| 训练阶段 | 样本规模 | 训练目标 |
| --- | ---: | --- |
| 第一轮 · 乐句生成 | 6,107 条 | 学习如何自然地接续音乐 |
| 第二轮 · 回答偏好 | 1,664 组 | 对比参考回答与机械复制的版本，减少直接照搬输入 |
| 第三轮 · 时间适应 | 1,120 组 | 比较加入时间扰动前后的样本，适应真人演奏中的节奏偏差 |

后两轮的对照样本由程序构造，训练时没有使用听众评分。

### 第四阶段｜V8 与本地运行优化

V8 保留 V7 的生成模型和演奏参数，改进了本地加载流程。启动器可以查找、校验和复用已缓存的基础模型。

### 第五阶段｜V9 与长短乐句分别训练

测试中，针对长句优化的模型在回答短句时偶尔会漏掉伴奏或高声部。V9 因此保留原有的短句适配器，另行训练长句适配器。

系统将输入时长四舍五入到 10 毫秒。短于 4 秒的输入使用短句适配器，达到 4 秒的输入使用长句适配器。

长句适配器的训练额外使用了 2,040 组训练样本和 1,280 组偏好对照。V9 同时更新了力度和停顿控制。

### 第六阶段｜特调版

在 V9 的基础上，项目使用配对的钢琴问答示范，分别微调长句和短句适配器。特调版沿用相同的时长判断方式，是当前在线钢琴的默认模式。

## 04 吉他技术迭代

### V1｜从音频中建立音乐问答

普通吉他输出连续的音频信号。V1 从声音中识别拨弦动作，将一次扫弦中相隔几毫秒的多个音归为一次演奏行为，再利用原录音中的声音重新组织回答，实现轮流演奏。

### V3 Preview 1–2｜实时双吉他合奏

V3 将交互方式扩展到同时演奏。系统引入单向门控循环单元（GRU）网络，持续分析真人吉他输入与 AI 已经演奏的声音，预测接下来的演奏行为。

| 技术参数 | 数值 |
| --- | ---: |
| 交互网络参数量 | 211,010 |
| GuitarSet 配对训练数据 | 100 组 |
| GuitarDuets 配对训练数据 | 21 组 |
| 配对训练数据总时长 | 约 98 分钟 |
| 音频处理块长度 | 40 ms |
| 演奏行为预测窗口 | 40–120 ms |

系统结合神经网络的预测结果、节奏、和声与吉他指法约束，决定下一次拨弦的时机、音高、力度和持续时间。Preview 2 还调整了试听混音。

### V3 Preview 3｜演奏表现控制

系统加入示范学习，进一步控制 AI 的音符密度、演奏力度和余音，探索第二声部在合奏中何时加入、何时为真人声部留出空间。

### V3 Preview 4｜接力演奏与自动扒谱

当前最新公开预览版集成了跟随停止、接力独奏、自动扒谱与重弹功能。项目还让 06 和 07 两个演奏器使用同一份乐谱，分别评估音符识别能力和实际演奏表现。

## 05 实验与评估

### 钢琴

| 测试项目 | 对照结果 | 更新后结果 |
| --- | ---: | ---: |
| 乐句过早判停次数 | 固定等待 800 ms，50 / 100 | 自适应等待，34 / 100 |
| 应答时间中位数 | V8，1,088 ms | V9，607 ms |

第一项实验回放同一组 100 条 MIDI 乐句。第二项实验在同一台电脑上使用 Edge 模拟 MIDI 输入，每版测试 18 次，统计最后一次松键至系统首次调用 Web Audio 播放的时间。测试未计入模型首次加载、物理 MIDI 输入、声卡及扬声器延迟，也未覆盖当前特调版。

### 吉他

| 离线扒谱测试 | 结果 |
| --- | ---: |
| 测试录音 | 30 条 |
| 标注音符总数 | 2,179 |
| 正确匹配音符 | 2,036 |
| 漏识别音符 | 143 |
| 额外识别音符 | 125 |
| **音符识别 F1** | **93.82%** |

测试使用一位未参与训练的吉他手的 GuitarSet 录音。音高一致且起音时间误差不超过 50 毫秒时，按一对一方式匹配。

在同谱重弹实验中，演奏器从 06 更新到 07 后，有声时段的平均响度误差从 6.43 dB 降至 6.05 dB。30 条录音中有 27 条改善，3 条退步。

**40 毫秒指音频处理块长度**，从实际拨弦到耳机出声的总延迟仍待测量。93.82% 的 F1 仅衡量离线音符识别表现，无法据此判断合奏时机或听众偏好。

## 06 使用与下载

| 产品 | 平台 | 入口 |
| --- | --- | --- |
| 钢琴工作室 1.1 | 浏览器 | [进入工作室](https://music-dialogue-studio.hstonell709.workers.dev/studio) · [我的作品库](https://music-dialogue-studio.hstonell709.workers.dev/studio?open=library) |
| 钢琴工作室 1.0 | 浏览器 | [用 ChatGPT 登录查看旧版作品库](https://music-dialogue-piano.hstonell709.chatgpt.site/studio?open=library) |
| 原版在线钢琴 | 浏览器 | [在线使用](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/) |
| Guitar V3 Preview 4 | Windows x64 | [下载](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) |
| Guitar V3 Preview 2 | macOS，支持 Apple 芯片和 Intel | [下载早期合奏版](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2) |

钢琴首次使用需要加载约 512 MB 的 AMT Small 基础模型。打开右上角设置，选择 **Download 512 MB**，或用 **Open file** 打开本机的 `pytorch_model.bin`。两个版本的模型都在本机运行。

在**钢琴工作室 1.1**，游客演奏后可点击 **Save**，下载包含本人和 AI 两条演奏轨道的 MIDI 文件。需要跨设备保存时，使用 Google 登录，创建个人资料，点击 **Save privately** 才会上传本次演奏及设置。在 **My library** 中可以回放、重命名、收藏、导出和删除作品。[隐私与授权说明](https://music-dialogue-studio.hstonell709.workers.dev/privacy)

如果看到 **Piano only**，说明 AI 模型尚未加载。完成加载后，点击 **Demo** 可听到预设的蓝色乐句和模型现场生成的红色回答。自己演奏时，点击 **Start**，等状态变为 **Listening**，用 MIDI 键盘或电脑键盘弹一句，松开所有琴键后等待回答。

吉他 Preview 4 的 Windows 启动器尚未签名。连接声卡和有线耳机后，按 **4** 自检，按 **8** 选择设备。按 **5** 选择跟停或按 **6** 选择接力，再按 **1** 打开设备。在主菜单直接按 **1** 可导入 WAV 或 FLAC 独奏录音。

## 07 开源与研究

[钢琴工作室 1.1 源码及登录配置](piano-studio/) · [原版钢琴源码](live-ui/) · [模型训练与复现](models/piano-training/README.md) · [钢琴实验结果](results/piano-dialogue/README.md) · [吉他 V3 源码](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3) · [完整技术文档](RESEARCH.zh-CN.md)

主分支的 `guitar-studio/` 目录保留 V1。查看 V3 实现，请使用上方 Preview 4 标签中的源码。

代码与文档采用 [MIT 许可](LICENSE)。使用 MAESTRO 训练的钢琴适配器遵循 CC BY-NC-SA 4.0。其他模型、录音与乐器采样的使用条件见[第三方声明](THIRD_PARTY.md)。
