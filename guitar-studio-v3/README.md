# 浮音吉他 V3 · 实时合奏

## [浮音吉他 V3 · 真人对照与接力合奏预览 4（实验 07）](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4)

**[下载 Windows x64 免安装包（137 MB）](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.4/Fuyin-07-Windows-x64.zip)** · [先听 29 秒 WAV](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.4/Fuyin-07-Compare.wav) · [下载九组离线盲听](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.4/Fuyin-07.html)

完整解压，双击 `启动浮音吉他.cmd`，按 **4** 自检。按 **1** 自动扒谱和重弹，**3** 用录音试合奏，**5** 现场跟停，**6** 接力独奏。预览 4 包含独立运行环境，无需安装旧版。[使用说明、听感对照和测试结果](PREVIEW-4.md)

## 旧版下载

**[浮音吉他 V3 · 示范学习预览 3](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.3)** · [扩展 ZIP](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.3/Fuyin-Guitar-V3-Study.zip) · [对照试听](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.3/Fuyin-Guitar-V3-Study-AB.wav) · [安装与使用](duo_lab/README.md)

预览 3 扩展沿用预览 2 的琴与运行环境，加入对合奏密度、力度和余音的控制。仅使用预览 3 时，请先解压下方对应系统的预览 2，运行一次，再装扩展。

## 实时合奏预览 2

[Windows x64](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.2/Fuyin-Guitar-V3-Windows-x64.zip) · [Mac（Apple 芯片和 Intel）](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.2/Fuyin-Guitar-V3-Mac.zip) · [先听一段](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.2/Fuyin-Guitar-V3-Duet.wav) · [六组对比试听](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.2/Fuyin-Guitar-V3-Listen.zip)

本版把真人和 AI 混在一起，让左右耳听到相同的声音。合奏、分轨、试听包都已更新。模型、指法和演奏时机保持不变。

你弹和弦，它可以在上面弹旋律。你开始独奏，它会尝试转到低音区伴奏。戴上耳机试一次，尤其听听换位和停顿。它会误判和弦，也可能进得太晚。

## 第一次使用

1. 只需下载对应系统的 ZIP，完整解压到可写的文件夹。Windows 双击 `启动浮音吉他.cmd`，Mac 双击 `启动浮音吉他.command`。首次运行会从包内准备环境。无需安装 Python、独显或前代浮音。
2. 按 **5** 跑一段公开示例。打开 `takes` 下这次生成的 `duet.wav` 听合奏，`duet-ai.wav` 单听 AI。按 **2** 可以拖入自己的 WAV 或 FLAC。每次输出保存在新目录。
3. 想现场合奏，先戴**有线耳机**、调低音量。优先将琴接入声卡，也可使用麦克风。按 **4** 选设备、输入通道和 AI 音量。输入输出尽量用同一声卡，接口类型须相同。默认收第一路。
4. 按 **1** 开始现场输入，首次使用可能要授予麦克风权限。先弹四小节和弦，换成四小节旋律，再停两秒。耳机只播放 AI，听自己的琴可以用声卡直接监听。不要用扬声器回放，当前没有回声消除。
5. 回车结束，屏幕显示处理超时、声卡状态和输入峰值。按 **3** 切换音色，**6** 用示例自检，**0** 退出。现场声音不写入磁盘，合奏在本机运行。

启动器未经数字签名或 Apple 公证。请从[本次发布页](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2)下载并核对 SHA256SUMS.txt。若设备的组织策略禁止运行，请遵循设备所在组织的规则。

## 现场和试听有什么差别

- 两者都只使用已到达的声音。离线试听保留居中混响和响度匹配，左右声道完全相同。现场仍只播放 AI 干声，在双声道设备上两耳相同。录音回放不能模拟真人听见 AI 后再调整节奏的过程。
- 支持 48 与 44.1 kHz。每块 40 毫秒，此外还要考虑设备缓冲、特征分析和模型等待。开始时会先听一小段。这里没有测出从拨弦到耳机出声的端到端延迟。
- [持续回放](reports/portable.json)在一台 Windows 电脑上用 48 kHz 尼龙弦按实际时间跑了三分钟，4,500 个回调没有错过期限。表中另有解压后的 Windows 版对三把琴和两种采样率的短测。[训练版与 CPU 版对照](reports/portable-parity.json)的三段输入合计 174 次动作，时间、音高与弦位相同。
- 如需反馈，最有用的是系统、声卡、输入通道、耳机类型、停止后显示的统计，以及哪个小节出现抢拍、迟到、抢旋律或不停。无需提供私人录音。

只听试听包时，完整解压并打开 `index.html`，可在同一位置切换音轨。推荐第五组，从第 8 秒听起。三个版本在第 10 秒之前完全一样，之后演奏者分别继续弹和弦、改弹旋律、停下来。

## 琴与演奏

| 编号 | 原始录音 | 用法 |
| --- | --- | --- |
| ① | [Meta Steel Guitar](https://github.com/facebookincubator/Meta-open-sound/releases/tag/meta-steel-guitar-v1.0.0) | 375 个单音，木吉他备选 |
| ② | [Karoryfer Shinyguitar](https://github.com/sfzinstruments/karoryfer.shinyguitar) | 麦克风 66% 加拾音器 34%，256 个拨弦和 80 个松弦样本，试扫弦 |
| ③ | [Meta Nylon Guitar](https://github.com/facebookincubator/Meta-open-sound/releases/tag/meta-nylon-guitar-v1.0.0) | 348 个单音，含指弹和拨片，默认音色 |

①、③ 原样复制二代整理的单音包，SHA-256 与二代封存值相符。② 来自公开 SFZ 样本，用本项目的采样器读取，未运行第三方插件。三者都用同一套逐弦收音和房间效果。第 6 组是人工写的 75 次弦接触，同谱同力度，三版约 −18.25 LUFS。演奏模型训练只读演奏语料。

## 训练方法与边界

1. [配对数据](reports/corpus.json)覆盖 100 组 GuitarSet 与 21 组 GuitarDuets 训练录音，两声部对齐的总时长约 98 分钟。交换两侧身份共享权重，不重复计算时长。29 组开发，38 组测试。校验全部 3 个上游压缩包，排除 GuitarDuets 中解码完全相同的 Valses Poeticos 5 2nd 双轨。
2. [GuitarSet 采集方式](https://ismir2018.ircam.fr/doc/pdfs/188_Paper.pdf)是同一位琴手先弹伴奏再叠录独奏。00–03 号训练，04 号开发，05 号测试。另外从 00–04 中移除 5 种曲谱、速度与调性组合，剩下的测试存在同谱异人。GuitarDuets 的同曲重录放在同一分区。实际压缩包 test 目录有 8 组，作者页面只提及 7 组无串音，不能保证这 8 组都没有串音。真人二重奏没有原始逐音真值，使用声学起音检测得到弱标签。
3. [交互模型](fy/model.py)有 211,010 个参数。每 40 毫秒输入真人和 AI 已播放的干声。单向 GRU 解析听到的音高与角色，联合网络预测未来 40–120 毫秒内的起音、密度、力度、时值和音级。节奏网络另看 2.4 秒的起音序列。第 29 轮开发集损失最低，保留该轮。角色预测只依赖对方，进拍预测同时依赖双方。
4. [乐句模型](fy/phrase.py)从 8,855 个音程转换样本学习下一音走向、时间间隔、持音和力度。开发集音程负对数似然 2.032，常数分布为 2.323。训练用伴奏标注，运行时换成模型听到的音高。二者存在偏差。指法、弦间时差和扫弦形状再从训练集估计。
5. [演奏决策](fy/music.py)叠加人工约束，包含和弦与调性估计、等待门限、音域、避重复和留白。音色克隆未启用。能力边界主要在和声歧义、抢拍或等太久、长句发展和对真人临场意图的理解。录音回放不会随 AI 改变演奏。

## 实际检查

[独立测试](reports/test.json)把自方历史固定为原始录音，比较正常听对方、遮掉对方特征、对方晚 1.6 秒。每对汇总两个方向后计算起音平均精确率 AP，再对曲目求平均。数值越大越好。它反映起音排序，不能直接表示悦耳程度。

| 测试 | 正常 | 只听自己 | 对方延迟 | 正常优于只听自己 |
| --- | ---: | ---: | ---: | ---: |
| 真人双吉他，弱标签 | 0.543 | 0.506 | 0.452 | 6 / 8 |
| GuitarSet 05 号 | 0.428 | 0.442 | 0.406 | 11 / 30 |

05 号声部分类在跳过首秒后平均正确率 97.1%。在录音中人为交换声部，116 个切换点里 115 个在两秒内开始连续 0.4 秒的正确分类。分类正确和实际让位是不同的事。不存在 99% 的真人意图识别结论。测试的 AP 不包含最终演奏约束，后续调整等待门限时也听过测试样例，下一轮整机评价需要新材料。

[相同开头的三个实验](reports/trials.json)使用 04 号录音，每次让模型听自己的实际输出。10 秒后只改变输入，统计第 11 至 20 秒的动作。真人继续伴奏时有 25 次主奏，换独奏后有 9 次伴奏，停下后有 0 次。停奏版本最后一次拨弦在 10.28 秒。550 个软件回调块全部等于逐块推理乘输出增益，无超时。每块 40 毫秒是处理节拍，实际硬件延迟未知。

[等待调整记录](reports/gate.json)保留正反例。分解和弦的最大空档从 4.96 降至 3.60 秒。旧 08、10、11 对应新 12、13、14，10 的最大空档从 2.44 增至 2.52 秒。新 12 有 30 次四弦、9 次三弦。第 1 组的上一版是加乐句模型前的 03。分轨会单独调节试听响度，不能把单轨 WAV 直接相加复原混音。

## 从源代码运行

本目录包含 CPU 模型和示例。三把琴的采样单独放在发行包里。将 Windows 或 Mac 发行包内的 `assets` 整个复制到本目录。建议使用 Python 3.12 独立环境，设置 `OPENBLAS_NUM_THREADS=1`。在本目录执行下列命令。

```sh
python -m pip install -r requirements.txt
python -m fy.portable --check
python -m fy.portable --example
python -m unittest discover -s tests -p 'test_portable.py' -v
python -m fy.portable
```

`--pace 180` 可在本机用预录片段做三分钟定时回放，不打开声卡。要做研究回归测试，可安装 `requirements-training.txt`，将试听包内的曲目、网页和署名放入本目录的 `listen/`，再运行 `python -m unittest discover -s tests -v`。早期独立真人声部 `03-ballad-human.wav` 未随包发布，对应历史比对会跳过。

## 研究复现

[数据与音源署名](credits.txt) · [主模型训练曲线](reports/fit.json) · [乐句训练曲线](reports/phrase.json) · [音源记录](reports/samples.json)

按 [fy/paths.py](fy/paths.py) 设置环境变量 `FY_ARCHIVE`。将 GuitarSet 的 annotation.zip、audio_mono-mic.zip 放入该目录下的 `guitar-studio/data/raw`，将 GuitarDuets.zip 放入 `guitar-studio-v2/lab/raw/12802440`。[数据脚本](fy/data.py)会核验上游压缩包。以下命令会覆盖同名模型和报告，请使用独立副本。

```sh
python -m fy.data
python -m fy.train --epochs 32
python -m fy.hands
python -m fy.rhythm
python -m fy.phrase
python -m fy.export_cpu
python -m fy.eval dev
python -m fy.eval test
```

历史试听混合了不同训练轮次，重新训练只生成当前模型。发行脚本为 [packaging/bundle.py](packaging/bundle.py)，会核验前代发行包的 SHA-256，仅提取运行环境。代码见 [LICENSE](LICENSE)，录音、音源与运行时各自适用对应许可。
