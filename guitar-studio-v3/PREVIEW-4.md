# 浮音吉他 V3 · 预览 4（实验 07）

**[下载 Windows x64 免安装包（137 MB）](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.4/Fuyin-07-Windows-x64.zip)** · [先听 29 秒 WAV](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.4/Fuyin-07-Compare.wav) · [下载九组离线盲听](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.4/Fuyin-07.html)

[在 GitHub 查看发布页](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) · [校验文件](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v3-preview.4/SHA256SUMS.txt) · [录音与音源授权](credits-07.txt)

## 先听同一句怎么弹

四遍播放的是同一段吉他短句，整体响度已匹配，左右耳听到相同的声音。重点听中间两遍的重音、连续拨弦和松手后的余音。

| 开始时间 | 版本 | 演奏时使用的信息 |
| --- | --- | --- |
| 0 秒 | 真人原声 | GuitarSet 麦克风录音节选 |
| 7.38 秒 | 06 | 自动扒出的谱 |
| 14.76 秒 | 07 独立重弹 | 和 06 相同的谱 |
| 22.14 秒 | 07 对照练习 | 谱和本段录音的逐音强弱、音高变化等参数 |

最后一遍展示跟着指定录音练习的效果。判断换一位琴手后能否弹得更自然，请比较第二、三遍。九组盲听页可在同一位置切换音轨，包含六组独奏和三组软件合奏或接力回放。下载 HTML 后用浏览器在本机打开。

## 在 Windows 上试弹

1. 完整解压到可写的文件夹，双击 `启动浮音吉他.cmd`。压缩包内含运行环境、尼龙弦音源、模型和盲听页。无需安装预览 2、预览 3 或 Python。此测试版未签名。
2. 按 **4** 先自检。按 **1** 拖入包内的 `examples/phrase.wav` 或有权使用的单人吉他录音。建议先试一段有清晰旋律的 WAV 或 FLAC。连续扫弦、复音和很轻的音容易出错。
3. 打开新生成的 `work/imitate07/local` 子目录。听 `compare.wav`，也可以按 **2** 只给 `sheet.json` 再弹。单段练习文件 `practice.npz` 包含从录音提取的参数，请和原始录音一样妥善保存。
4. 按 **3** 用录音试合奏。结尾直接回车跟停，输入秒数可让 AI 接力独奏。输出包括 `duet.wav` 和 `ai.wav`。
5. 现场先接有线耳机、调低音量。按 **7** 选风格，**8** 选设备和输入通道，**9** 切换缓冲。按 **5** 选跟停，**6** 选接力。再次输入 **1** 才会打开设备。按回车停止，主菜单按 **0** 退出。

现场只输出 AI，可用声卡直接监听自己的吉他。设备输入不会保存，现场和文件合奏都不用逐音练习参数。本程序不做扬声器回声消除。接力时先弹几小节，停约两秒，等 AI 继续后再弹回来。长休止有时会被误判成交接，重新入奏时也可能抢拍。

## 这次验证了什么

- 采用 GuitarSet 分人和伴奏版本划分。四位琴手的 100 条用于训练，另一位的 25 条用于验证，一位未参与训练的琴手提供主测试的 30 条。其余 25 条另作伴奏版本留出。主测试中的五条同时留出了琴手和伴奏版本。
- 在 30 条主测试中，自动扒谱匹配 2,179 个标注音中的 2,036 个，漏掉 143 个，多出 125 个。匹配要求音高一致、起音误差不超过 50 毫秒、一对一计数。F1 为 93.82%，只衡量音符识别。
- 给 06 和 07 相同的自动扒谱结果，独立重弹的有声时段强弱误差均值从 6.43 降至 6.05 分贝，27 条改善，3 条退步。双重留出的五条中四条改善。主测试只有一位新琴手，尚无真人盲听评分。
- 本机按实际时间回放，低延迟档有 5 / 12,773 个音频块未及时就绪，由缓冲补上。稳定档增加 40 毫秒等待，4,598 个块均及时就绪。没有测量真实吉他、声卡到耳机的端到端延迟。当前仅提供 Windows x64 的 07 便携包。

## 源码运行

在本目录使用 Python 3.12 和独立虚拟环境。先下载本页的 Windows ZIP。导入工具只从本地校验过的 ZIP 提取三份音源、授权文件和一段示例，不会运行包里的程序。已有不同内容的同名文件会保留并提示冲突。

```sh
python -m pip install -r requirements.txt
python packaging/import_07.py /path/to/Fuyin-07-Windows-x64.zip
python -m duo_lab.imitation.local --check
python -m duo_lab.imitation.local --file examples/phrase.wav
python -m duo_lab.imitation.local --duet examples/duo.flac --seconds 30
python -m duo_lab.imitation.local
```

可单独运行公开回归测试，不需要麦克风或训练语料。

```sh
python -m unittest discover -s tests -p test_preview4.py
python -m unittest discover -s tests -p test_portable.py
python -m unittest discover -s tests -p test_study.py
```

[演奏动作](duo_lab/tech/)、[扒谱与重弹](duo_lab/imitation/)、[接力独奏](duo_lab/relay.py)和[推理权重](models/)位于本目录。源码版把交接模型放在 `models/`，复用预览 3 的 `duo_lab/style.npz`。便携包自带相同推理所需的参数。本次发布不含私人示范录音、逐段练习数据或完整训练语料。
