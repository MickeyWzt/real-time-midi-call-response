# 浮音吉他工作室 V2 · Mac 试用版 1

[下载 Fuyin-Guitar-V2-Mac.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v2-preview.1/Fuyin-Guitar-V2-Mac.zip) · [发布页](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v2-preview.1) · [接琴与启动](先读我.txt)

这个目录独立运行。使用吉他或录音输入，生成新的吉他乐句和波形。包含多轮问答、可选的参考音色校准、逐弦动作、音符衔接和整场录音。保持了原先的节拍安排。高音、换把、复杂扫弦的音色和节奏仍可能不自然。实际吉他、外部声卡、往返延迟与盲听偏好需另行验证。

## 在 Mac 上使用

完整解压下载的 Mac ZIP。双击 **启动浮音吉他.command**。同时包含 Apple 芯片和 Intel 两套运行环境，首次仅在本目录展开所需的一套。仅本机访问，默认不开麦克风。先选练习曲并按空格，再接耳机与声卡，进入 **现场合奏**。输入与输出选择 Core Audio，选对吉他通道。若没有声音，请检查 [Mac 麦克风权限](https://support.apple.com/zh-cn/guide/mac-help/mchla1b1e1fe/mac)。

启动器未做 Apple 公证。请核对来源与校验值，按 [Apple 关于未识别开发者的说明](https://support.apple.com/zh-cn/guide/mac-help/mh40616/mac) 决定是否打开。不需要关闭系统安全保护。退出时在终端按 Control+C。保留已保存的 takes 后，可以移走整个目录。

## 从源码运行

GitHub 自动附带的 Source code 压缩包没有模型。可从发布页下载 guitar-v2-data.zip，解压到这个目录，使 models、instruments、examples 与 studio 同级。使用 Python 3.12 和 requirements.txt 中的依赖运行 `python check_install.py` 及 `python -m studio web`。数据清单见 [assets.json](assets.json)。独立包可以运行 `./启动浮音吉他.command --check`，它会校验资产、载入音源、核对 11 条示例及本机网页的 WAV 返回，不会打开麦克风。

This is a local, audio-in/audio-out guitar preview for Apple silicon and Intel Macs. Extract the entire Mac ZIP, open the command file and keep Terminal running. The runtime is included. The test checks local playback files, not the physical interface. [Credits](THIRD_PARTY.md).
