# 用普通电吉他和 AI 对话

本文记录的是将吉他转为 MIDI 并接入钢琴引擎的早期方案。[当前吉他 V3](../RESEARCH.zh-CN.md#吉他系统) 直接处理音频，支持实时合奏、跟停与接力。

吉他接声卡的 **Instrument / Hi-Z** 输入。吉他桥一边将拨弦转换成 MIDI 音符，一边在内存里保留这句演奏的拨弦波形。Live Studio 和 Music Dialogue 继续使用原来的 AMT 生成回应音符，再由吉他桥用这把琴的采样演奏回应。

**听同一把吉他先弹再答。** 前半段是 8 个直录电吉他单音，后半段是现场版返回的 8 个音，由刚才的吉他采样发声。原句保留录音电平，回应使用默认的 0 dB 相对增益，中间留半秒便于对照。[同音色试听（6.6 秒）](../examples/guitar/same-guitar.wav) · [单独的吉他原句](../examples/guitar/call.wav) · [旧版钢琴回应对照](../examples/guitar/dialogue.wav)

## Windows 快速开始

在本工程根目录运行。识别器可以单独安装。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-guitar.txt
.\.venv\Scripts\python.exe code\guitar_midi.py list
```

装好依赖后，也可以用 `.\code\start_guitar_input.ps1` 查看设备。脚本接受相同参数，例如 `.\code\start_guitar_input.ps1 live --device 3 --channel 1 --rate 48000`。

1. 打开 loopMIDI，建立 `MFP Guitar` 和 `MFP Guitar Reply` 两个端口。前者把吉他音符送进 AI，后者把 AI 的旋律送回吉他桥。演奏时保持 loopMIDI 和吉他桥运行。
2. 吉他先接声卡的干声输入。在声卡上打开 **Direct Monitor**，将耳机或音箱接到声卡。把电脑的 AI 播放输出也选到这张声卡。输入通道选吉他插孔，避开声卡的系统回录通道。
3. 在声卡上打开 Instrument / Hi-Z，调输入增益，让轻拨可见电平、重拨不会削波。下面以设备 `3` 的第一个输入通道为例。以 `list` 显示的本机输入设备编号替换 `3`。

```powershell
.\.venv\Scripts\python.exe code\guitar_midi.py live --device 3 --channel 1 --rate 48000
```

4. 网页版打开「演奏设置 → 连接 MIDI」，选 `MFP Guitar`，再点「开启 AI 对话」。现场版同样在 MIDI 输入选择 `MFP Guitar`。两端会自动把吉他回应送到 `MFP Guitar Reply`。如果需要指定耳机或声卡输出，在吉他桥命令后加 `--output-device` 和设备编号。切回普通 MIDI 键盘即可使用钢琴音源。

如需在已有的 Music Dialogue 网页工程中加入这项功能，可以使用随仓库发布的接入代码和测试。[网页版接入说明](../integrations/motif-dialogue-web/README.md)

现场输入支持 44.1 和 48 kHz。双输入声卡插在第二路时用 `--channel 2`。默认门限为 −58 dBFS。空弦已消音仍频繁触发时可以试 `--gate-db -50`，轻拨进不来时可调低门限或提高声卡输入增益。`Ctrl+C` 会释放当前音符。声卡停止送样时，程序释放音符并退出，接回声卡后重新运行。

在 Linux ALSA 和 macOS 上，吉他桥会在缺少同名端口时创建虚拟发送和接收端口。Jetson 的模拟输入、音频驱动和整机延迟仍待真机测试。

## 音色、响度和模型

吉他桥优先选刚弹过的同音，有新音高时选这句里最近的音来移调。起音来自实际拨弦，长音用琴弦录音中相位接近的片段循环衰减。弹过的音域越宽，跨音区移调越少。远距离移调、很长的延音和推弦会与真人再弹有差异。若效果器或音箱染色只在声卡监听之后出现，要让回应也带上它，可以把两者送入同一条后级效果链。音箱录音请使用合适的麦克风或录音线路输出。

默认 `--reply-gain-db 0` 根据最近最多 8 次有效拨弦的电平调整回应，并保留 AI 音符的轻重。想让回应轻一些用 `--reply-gain-db -3`，响一些用 `--reply-gain-db 3`，范围为 −36 至 +18 dB。声卡的 Direct Monitor 混音旋钮、系统音量和耳机音量仍会影响听感。现场请把两路送到同一副耳机进行比较。

两端的默认模型都是 `stanford-crfm/music-small-800k`。本机现场版加载的权重与网页版清单的 SHA-256 完全相同。模型负责产生音符，吉他采样器负责发声。本次现场运行有 4 个 AMT 音符和 4 个旋律补全音符。Edge 本机版走 `controlled_amt`，回应经 MIDI 返回，网页钢琴启动次数为零。

同一段 WAV 经过 Windows 虚拟 MIDI 端口和真实 PortAudio 播放流时，输入有效电平为 −33.50 dBFS，现场版回应为 −32.44 dBFS，网页版回应为 −32.91 dBFS。测量使用 20 ms 帧，保留距各段最响帧 20 dB 以内的帧，再求均方根。该值描述数字信号，耳机处的声压取决于声卡混音和播放设置。[本次音频与模型核验](../results/guitar_tracking/reply-audio.json)

## 用同一段 WAV 试两种软件

先在要测试的软件中选好端口并开启对话，然后播放样例。回放使用和现场相同的流式识别器，按录音速度发出 MIDI。如果需要对照两个版本，分别重新播放一次。

```powershell
.\.venv\Scripts\python.exe code\guitar_midi.py replay examples\guitar\call.wav
```

回放在输入结束后保持监听 15 秒，让 AI 回应通过声卡发声。较慢的模型可以加 `--reply-wait 30`。要离线听完整的原句与回应，可用随附的现场回应 MIDI 文件重新生成试听，也可直接在此命令上调整增益。

```powershell
.\.venv\Scripts\python.exe code\guitar_midi.py render examples\guitar\call.wav examples\guitar\reply.mid --out "$env:TEMP\guitar-dialogue.wav" --reply-gain-db 0
```

只想看看识别出了哪些音时，可以直接导出标准 MIDI。用琴卷帘打开文件即可查看。这个命令也适用于没有声卡和虚拟端口的电脑。

```powershell
.\.venv\Scripts\python.exe code\guitar_midi.py replay examples\guitar\call.wav --no-port --save-midi "$env:TEMP\mfp-guitar-call.mid"
```

样例按时间顺序应得到 MIDI 音高 `42, 44, 45, 47, 49, 50, 52, 54`。WAV 支持 22.05、44.1、48 kHz，立体声文件用 `--channel` 指定有吉他的声道。

## 识别范围与实测

当前版本面向 E2–E6、A4 = 440 Hz 的清音单旋律。程序每约 5 ms 更新一次，从最近最多 46 ms 的波形估计周期，用拨弦起音、音量变化和连续帧的一致性决定何时发送音符。两次相同音高的清晰拨弦可以产生两对 MIDI 事件。余振上很轻的同音重拨仍可能合并，和弦、重失真与连续推弦超出本版验证范围。

在 Guitar-TECHS 的 P1 上选参数并冻结识别代码，再在另一位乐手、另一把琴的 P2 上做第一次独立测试。首次精确率 / 召回率为 P1 的 97.85% / 92.76% 和 P2 的 81.94% / 95.35%。随后在另一组 EGFxSet 直录上发现，一次拨弦的余振越过释放门限后会立即重新触发。修复只改变了释放门限，新增了合成余振回归测试。下表是交付版本的复测成绩，P2 的全组合计与首次盲测相同。[第一次冻结测试的记录](../results/guitar_tracking/first-pass.json)

每组包括整段独立拨弦和全部 12 个调的音阶。只评分 E2–E6 的参考音符。音高正确且发出时刻离逐弦标注起音不超过 ±50 ms 才计为匹配，每个事件只能使用一次。预设目标为精确率 ≥95%、召回率 ≥90%、Note On 可用时间 P95 ≤80 ms。

| 指标 | P1 开发组 | P2 最终复测 |
| --- | ---: | ---: |
| 标注音符 / 检出音符 | 3,769 / 3,559 | 3,484 / 4,054 |
| 正确匹配 | 3,496 | 3,322 |
| 精确率 / 召回率 | 98.23% / 92.76% | 81.94% / 95.35% |
| 多报 / 漏报 | 63 / 273 | 732 / 162 |
| 起音窗口内错一个八度 / 疑似合并同音连拨 | 0 / 20 | 0 / 3 |
| Note On 相对标注的延迟 P95 | 8.98 ms | 17.33 ms |
| 已匹配音符中，收音误差 ≤50 ms | 3,180 / 3,496 | 2,736 / 3,322 |
| 收音绝对误差 P95 | 78.01 ms | 365.17 ms |

**P2 没有通过精确率目标。** 如果只看 P2 的独立拨弦文件，137 个标注中命中 136 个，程序共发出 147 个音。P2 全组 732 个多报中，721 个出现在音阶录音。这里的多报表示无法和标注配对，结果保留了逐弦拾音器提供的原始标注。[P1 逐录音结果](../results/guitar_tracking/P1.json) · [P2 逐录音结果](../results/guitar_tracking/P2.json)

部分分歧需要对照录音听辨。例如 `P2_scales_D.wav` 在 30.96–32.55 秒之间没有音符标注，识别器在 31.51 秒和 32.02 秒发出了 C♯4 和 B3。独立检查两个音中段各 200 ms 的波形，最强频谱峰分别为 275.9 和 245.6 Hz，都能看到二次谐波，与这两个音高相符。表中仍将这两次计入多报。

**单拨一根弦并让它自然衰减。** 另取 EGFxSet 的 Stratocaster 清音直录，每份录音长 5 秒，实测 WAV 为 48 kHz、24 位单声道，参考音高由弦号和品位确定。开发组覆盖琴桥、中间、琴颈三档拾音器，各取六根弦的空弦、5 品和 12 品，共 54 段。门限修复后，53 段全程只发出一个正确音，另 1 段先报错音后纠正。锁定修复后，再用之前未测的两种组合拾音器及 2、7、15 品测试 36 段，**36 段的第一个音都正确，35 段全程只报一次，1 段多报了一次**。这个测试衡量单次拨弦，连续演奏看上表的音阶成绩。[EGFxSet 录音方法](https://egfxset.github.io/) · [开发组逐音记录](../results/guitar_tracking/EGFxSet-development.json) · [保留组逐音记录](../results/guitar_tracking/EGFxSet-heldout.json)

延迟取实际发送所需的最后一个采样时刻。为避免 ±50 ms 的命中条件截短尾部，延迟统计另用 ±250 ms 配对，P1、P2 分别匹配到 3,500 和 3,330 个音。吉他录音的参考时钟是逐弦 MIDI 拾音器。用已知起音采样点的合成拨弦覆盖 49 个半音和三档力度，每个采样率 147 次，44.1、48 kHz 的发送延迟 P95 分别为 34.92、30.00 ms。两种采样率各回放 60 秒数字静音，均为零触发。声卡采集缓冲、操作系统调度、音源与扬声器带来的延迟需要在实物上另测。

首版钢琴回应的历史联调将同一段 `call.wav` 通过 Windows 上的 loopMIDI 分别送入两个应用。现场版收到 8 个音，输出了 8 个配对的回应音，其中 6 个来自 AMT，2 个来自旋律补全。Edge 的本机模型收到相同的 8 个音，通过 `controlled_amt` 路径生成 9 个回应音。网页在吉他输入阶段没有启动钢琴声音，回应阶段测得非零的 Web Audio 输出。旧版钢琴回应试听取自同一 MIDI 原句的另一次采样，4 个 AMT 音符和 4 个补全音符经项目的 4Front Piano 渲染成立体声，并按现场版日志中的播放时刻与吉他对齐。这些检查使用 WAV 回放，现场真琴和硬件效果器仍待实测。[最终联调记录](../results/guitar_tracking/integration.json)

## 复测与录音来源

官方原始文件包可从 Guitar-TECHS 下载，取 `P1_singlenotes`、`P1_scales`、`P2_singlenotes`、`P2_scales`。评测程序会读取解压目录中的 `audio/directinput` 及对应的 `midi` 文件。本轮官方原包下载返回 HTTP 504，实测采用固定版本的公开镜像，使用其 22.05 kHz 单声道 WAV 和六轨 `note_midi` JAMS 标注。镜像说明没有标出每个文件取自原包的哪个录音通道，不能据此认证原始 DI 通道或原始采样率的表现。[原作者项目](https://guitar-techs.github.io/) · [官方数据](https://zenodo.org/records/14963133) · [本次实测的固定版本](https://huggingface.co/datasets/ryangowe/guitar-chord-mix/tree/4448053ced18e67a9f66bfab47ac2de3cc0b4521/clips/guitar-techs)

下载镜像中这两位乐手的全部 `scales` 和 `singlenotes` 的 WAV 与同名 JAMS，放在同一目录。以下以 `D:\Guitar-TECHS` 为例。

```powershell
.\.venv\Scripts\python.exe code\evaluate_guitar.py D:\Guitar-TECHS --player P1 --out P1.json
$frozen = (Get-Content P1.json -Raw | ConvertFrom-Json).tracker_sha256
.\.venv\Scripts\python.exe code\evaluate_guitar.py D:\Guitar-TECHS --player P2 --tracker-sha256 $frozen --out P2.json
```

EGFxSet 的逐音 JSON 同时给出源文件相对路径和参考音高。将对应 WAV 放在 `Clean/拾音器/弦号-品位.wav`，把 `D:\EGFxSet` 换成该目录的上一级即可复测保留组。实测使用数据镜像中该版本的 WAV 表示。[固定数据版本](https://huggingface.co/datasets/taohu/egfxset/tree/6b50483af117fb0f6066e9a844beb0705123674c)

```powershell
.\.venv\Scripts\python.exe code\evaluate_guitar.py D:\EGFxSet --isolated-manifest results\guitar_tracking\EGFxSet-heldout.json --tracker-sha256 $frozen
```

`examples/guitar/call.wav` 节选自镜像中的 `P1_scales_A.wav` 前 3.65 秒。原始演奏来自 Hegel Pedroza、Wallace Abreu、Ryan M. Corey 和 Iran R. Roman 的 Guitar-TECHS（ICASSP 2025），镜像由 ryangowe 整理。`dialogue.wav` 使用同一节选并叠入本项目生成的回应。`same-guitar.wav` 保留同一原句，并用其中的拨弦采样演奏随附 `reply.mid` 的旋律。三段随附示例音频按 CC BY 4.0 提供。[录音与许可说明](https://guitar-techs.github.io/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
