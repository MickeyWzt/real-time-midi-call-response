# 试听录音和处理记录

工作室只在点选示例时打开这些文件。处理你的录音时，音源只取自那一轮输入。各文件夹中的 input.wav 为提供给识别器的信号，reply.wav 为新生成的回应，dialogue.wav 在两者之间插入 340 毫秒。legacy.wav 为之前吉他桥生成的输入音色版，compare.wav 按原句、此前回应、新回应排列。对照中的此前回应做过电平匹配，两版的乐句内容和长度可以不同。

## 真琴演奏片段

- **acoustic** 取自 [rodriler 的 isolated-guitar-chords](https://huggingface.co/datasets/rodriler/isolated-guitar-chords/blob/07371b25b9cdd830638c4ffd5ed8b8a150d7f696/data/Test/A/A_acoustic_guitar_fender_fa_series_test_5.wav)。原声木吉他 A 大三和弦，取 0.30–4.23 秒，幅度乘 0.16。
- **groove** 取自 Sebastian Murgul、Johannes Schimper 和 Michael Heizmann 的 [Klangio-GST-MM-2025](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/dataset/klangio-gst-mm-2025/recording_2027_line.wav)，使用开发组的拾音器音轨。取 0.43–7.69 秒，开头 82 毫秒置零并渐入 12 毫秒以避开上一句的余音，末尾淡出 50 毫秒，峰值调至 0.86。回应重新排列连续扫弦并调整时长和增益。该条目随附[上游 Apache 2.0 许可全文](Klangio-LICENSE.txt)。[录音和标注方法](https://arxiv.org/abs/2508.07973)。
- **bend、electric** 来自 [Guitar-TECHS](https://zenodo.org/records/14963133)，作者为 Hegel Emmanuel Pedroza Villalobos、Termeh Taheri、Wallace Abreu、Ryan M. Corey、Iran R. Roman。推弦取 P1_techniques/audio/directinput/directinput_Bendings.wav 第 1 通道前 1.32 秒，末 50 毫秒淡出。电吉他和弦取[镜像](https://huggingface.co/datasets/ryangowe/guitar-chord-mix/tree/4448053ced18e67a9f66bfab47ac2de3cc0b4521/clips/guitar-techs)中 P1_chords_Set4_maj.wav 的前 1.03 秒，幅度乘 3。
- **fingerstyle** 取自 Qingyang Xi、Rachel M. Bittner、Johan Pauwels、Xuzhou Ye、Juan Pablo Bello 的 [GuitarSet](https://zenodo.org/records/3371780)。截取 04_SS3-84-Bb_solo_mic.wav 前 7.10 秒，末 50 毫秒淡出。来自开发集。

## 真实单弦录音的混音

以下原句来自 Hegel Pedroza、Gerardo Meza、Iran R. Roman 的 [EGFxSet](https://zenodo.org/records/7044411)，经由[固定版本镜像](https://huggingface.co/datasets/taohu/egfxset/tree/6b50483af117fb0f6066e9a844beb0705123674c)获取。单弦音色来自真实录音，演奏次序和动作由程序构造。

- **eight-strokes、string-skips** 使用 Clean/Neck 各弦 0、5、12 品，经裁剪、调电平、移调和混音。交替八扫的扫间隔为 420 毫秒，弦间隔为 11 毫秒。跨弦片段从 E2 到 E4，结尾为 Em。
- **rapid** 使用 Clean/Middle 采样。每 125 毫秒一次，弦间隔为 7 毫秒，交替上下扫 C、C、G、G、Am、Am、F、F。
- **double、triple** 由双弦和三弦的单独采样叠加，按给定时间轨迹施加连续变调。随机种子分别为 789519 和 618573。以 12 kHz 生成，供多声部运动检查。
- **drive、[pedals.wav](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/pedals.wav)** 取自 Bridge 拾音器的效果器采样。对同一组 E4、G4、A4、B4、A4、G4、E4 做切片、淡入淡出和交叠。每次给算法的只有一种效果的输入。连听文件将每组的输入和回应按相同增益调节后拼接，组间停顿 720 毫秒。

| 效果器 | 原句开始 | 回应开始 |
|---|---:|---:|
| Chorus | 0.00 秒 | 3.81 秒 |
| RAT | 7.63 秒 | 11.44 秒 |
| Digital Delay | 15.51 秒 | 19.32 秒 |
| BluesDriver | 23.74 秒 | 27.55 秒 |
| Hall Reverb | 31.37 秒 | 35.18 秒 |
| TubeScreamer | 39.03 秒 | 42.84 秒 |

除单独注明的 Klangio 条目外，以上声音材料及其音频改编依照 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。各回应对来源录音做过切片、顺序和节奏调整、变调、频带及响度处理。素材作者没有为本系统的实际效果背书。[IDMT-SMT-Guitar](https://zenodo.org/records/7544110) 仅用于本机检查，包内不含其原始或改编音频。

## 发行页试听

[groove.wav](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/groove.wav)、[acoustic-compare.wav](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/acoustic-compare.wav) 和 [pedals.wav](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/pedals.wav) 分别对应连续扫弦连听、原声木吉他新旧版本对照和六组效果器连听。

[acoustic-modes.wav](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/acoustic-modes.wav) 使用上文 rodriler 的 A 和弦片段，[melody-modes.wav](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v1/melody-modes.wav) 使用上文 GuitarSet 的旋律片段。两条均按原句、呼应、留白、展开拼接，间隔 500 毫秒，沿用各自的 CC BY 4.0 署名。木吉他的三次回应分别从 4.43、9.12、12.96 秒开始，旋律版分别从 7.60、15.35、21.87 秒开始。
