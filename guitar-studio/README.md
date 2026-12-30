# Music Dialogue · 吉他工作室

这里保存的是 **V1 录音问答**。实时合奏、接力独奏与离线扒谱的开发过程见[吉他技术文档](../RESEARCH.zh-CN.md#吉他系统)。[V3 源码与报告](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3) · [网页试听](https://mickeywzt.github.io/real-time-midi-call-response/#guitar)

[下载 Windows x64 独立包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/guitar-studio-windows-x64.zip) · [发行说明与校验值](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v1) · [从源码启动](#源码版) · [训练与复测](training/README.md)

Guitar Studio v1 is a local audio-in, audio-out guitar instrument. On Windows x64, extract the complete ZIP and run the `.cmd` launcher whose name starts with `启动`. Choose an example, press Space to listen, or drop in a solo recording. No MIDI routing or piano model is required.

先听[连续扫弦](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/groove.wav)，7.60 秒处开始回应。原句 G → C → D，共 33 扫。回应重新安排成 D → C → G，共 29 扫。大部分相邻动作沿用录音里原有的扫弦节奏和余音。

## 从这里开始

1. 使用源码时，双击仓库根目录的 **启动吉他.cmd**。使用已发布的独立包时，先完整解压到自己有写入权限的短路径，再双击包内以 `启动` 开头的 `.cmd` 文件。保留启动窗口，工作室会在浏览器中打开本机页面。没有自动打开时，可以复制窗口里的 127.0.0.1 地址。
2. 按空格试听。也可以把一段吉他独奏拖进页面，选「呼应」「留白」或「展开」。点击波形跳转，切换「原句」「回应」看六弦图，点击「换一句」生成另一种接法。
3. 点击「保存这一轮」后，工作室在 guitar-studio/takes 下为这轮创建独立目录。input.wav、reply.wav 和 dialogue.wav 分别是输入、回应和连听版，performance.json 记录了分组、弦号、音高变化、使用过的声音片段和耗时。网页只保留最近一轮可供保存。
4. 也可以把文件拖到上一级 **拖入吉他录音.cmd**，直接输出这四个文件。多个文件会逐个处理。关闭页面会停止监听，按启动窗口中的 Ctrl+C 可彻底退出服务。

**两套入口独立。** 用吉他时无需启动钢琴程序、原来的吉他桥或虚拟 MIDI 端口。原有钢琴继续使用原入口。吉他运行时只读取这里的六个模型，在 CPU 上推理。网页与本机进程通信，程序没有上传音频、自动重训或后台联网下载的步骤。若同时开启两个程序，仍会共享电脑算力和物理声卡，独占设备的驱动可能限制并用。

## 录音和现场

- 文件支持单声道或立体声，12 至 192 kHz，最长 45 秒，网页上限 48 MiB。推荐 WAV 或 FLAC，也可尝试 MP3、AIFF、OGG。部分采样率在读取时转成 48 kHz。保存的 WAV 为 24 位 PCM，保留自己的录音原文件。
- 现场请先戴耳机并调低音量。木吉他可用麦克风或拾音器，电吉他可用声卡的乐器输入。希望保留箱体、失真、合唱或混响时，将处理后的声音送入吉他工作室。仅存在于监听支路的效果不会出现在干声录音中。
- 选择「现场」，选对输入、左 1 或右 2 通道和耳机输出。建议同一声卡的 WASAPI 输入和输出，使用共同支持的 48 或 44.1 kHz。按「开始听琴」后才会开启音频输入。回应播放时暂停采集以减少反馈，按 Esc 停止。
- 先弹 2 到 4 秒并停下。太早接句可把停顿调到 480 或 800 毫秒，休止太久可换成 200 毫秒。底噪会触发时提高启动电平，轻弹漏掉时降低。每轮最多 18 秒，也可以点「现在接句」。停顿长度和计算、驱动延迟是不同的时间。
- 如果提示过载，降低录音端增益再录。只在没有常规起音且输入明显过载时，会尝试从持续的共鸣估计一个和弦，此时扫弦方向可能为空。已经削掉的波形无法复原。

## 建议试听

[木吉他三种接法](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/acoustic-modes.wav) · [旋律三种接法](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/melody-modes.wav)。这两条音频先放原句，再依次播放「呼应」「留白」「展开」。下表中没有下载链接的片段可以在工作室的示例栏直接选择。

| 文件 | 回应开始 | 留意什么 |
|---|---:|---|
| [木吉他新旧对照](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/acoustic-compare.wav) | 4.27 秒上版，8.37 秒新版 | 两版都用输入音色。听扫弦的起音、箱体尾音和新加的 Asus4 |
| [连续扫弦](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/groove.wav) | 7.60 秒 | 真实连续演奏里的上扫、下扫、留音和落点 |
| 推弦 | 1.66 秒 | 真琴的一次起音带着连续音高运动，接着在新音高收住 |
| 木吉他旋律 | 7.44 秒 | 旋律动机怎样延续和改变 |
| [六种效果](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/pedals.wav) | 首组 3.81 秒 | 相同七个音使用六套真实单音采样。每组先听原句再听回应 |
| 跨弦和 Em | 3.14 秒 | 低 E 跳到高 E，结束保留整扫 |
| 快速交替扫 | 1.66 秒 | 以每 125 毫秒一扫构造的八次触弦 |
| 双音 和 三弦 | 1.59 和 1.69 秒 | 真实单弦样本叠加的变音实验，六弦图中可看音高曲线 |

连听版文件人为留出 340 毫秒间隔，方便辨别交接处。上版对照另有 500 毫秒间隔。现场由停顿检测器决定交接。完整的 11 段示例、录音出处与剪辑方式见[来源说明](examples/SOURCES.md)。

## 怎样接句

程序同时保留输入波形与吉他动作。多根弦扫过的先后、把位、八度、重复音和可追踪的弯音都属于动作描述。音高可以用半音编号表示，实际发声取自本轮波形。一次扫弦只交给乐句规划一次，逐弦时间差用于重放。模型提供间隔、音程、触弦数量、时值、重音和方向的预测，程序结合指法、乐句结构与落点作选择，尽量保留同一段录音中自然连续的扫弦。

假设六弦标准调弦 E2 A2 D3 G3 B3 E4，单路信号不能唯一反推弦位。六弦图上面为细弦，竖排代表同一个动作，箭头表示估计的方向。波形旁的变化线表示相对音高。回应图展示计划，不能当成对生成音频的逐音复核。实际推弦、滑音、揉弦的名称是依据轨迹估计的。

未弹过的音可能需要移调或从和弦中分离，音色和时值会随之改变。长混响、强失真、鼓或人声伴奏、过载、特殊调弦及相邻弦泛音重叠都可能降低可靠性。当前最多对三根同时发声的弦追踪独立变化。四到六弦的大扫仍可整体回应。

[验证方法和实测结果](reports/验证.md) · [第三方运行组件](THIRD_PARTY.md)

## 源码版

使用 Windows x64 和 Python 3.12 时，可在初次运行前双击本目录的 setup.cmd。它会创建单独的 .venv，安装依赖，并下载校验模型与试听文件。之后从项目根目录运行启动脚本。直接使用独立压缩包时无需执行安装步骤。

手动安装时，在仓库根目录打开 PowerShell。

```powershell
cd guitar-studio
python -m venv .venv
$py = '.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py tools/fetch_assets.py
& $py -m studio web
```

已下载[模型和试听资源包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/guitar-studio-assets.zip)时，用以下命令代替自动下载。把路径换成你的 ZIP 所在位置。

```powershell
& $py tools/fetch_assets.py --file 'D:\Downloads\guitar-studio-assets.zip'
```

校验工具会检查 ZIP 及每个模型和 WAV 的 SHA-256。已有文件与发布版不符时，它会停止，避免改写你的训练结果。源码检验和文件接句可以在同一目录运行。

```powershell
& $py tools/fetch_assets.py --check
& $py tools/verify_release.py
& $py -m unittest discover -s tests -p 'test_*.py' -v
& $py -m studio take examples/groove/input.wav --mode answer
```

[资源索引](assets.json) · [首次发布的离线包验证](reports/portable.json) · [滚动分析对照](reports/rolling.json)
