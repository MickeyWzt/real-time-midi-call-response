# Music Dialogue Piano V9

此目录保留独立的 V9 三档播放器及其构建工具。[当前在线钢琴](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/) 默认使用特调版（Custom），另外保留 CRD · V9、Jazz 和 Original。参阅 [Live 使用指南](../../../live-ui/README.md) 和[训练与评测记录](../../../RESEARCH.zh-CN.md#钢琴微调)。

左手按住和弦，右手弹旋律，松开最后一个键后等钢琴回答。选择原版、爵士或 CRD，再点「重答上句」，即可用同一句和同一随机种子比较。重新演奏会产生新种子。默认选择 CRD。

[下载已构建的 V9 播放器](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/piano-v9-player.zip) · [离线听 V6 至 V9 的区别](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/piano-listening.zip) · [实测和限制](../../../results/piano-dialogue/README.md)

播放器解压后，Windows 用户双击 `start-piano.cmd`，其他平台运行 `python -X utf8 scripts/local_piano.py`。需要 Python 3.11 或更高版本，无需 Node.js。底模另备，查找位置见下。原版和爵士保留各自的音高模型。CRD 输入时长按 10 毫秒四舍五入，不足 4 秒沿用 V8，达到 4 秒启用长句适配器。三个档位共享更新的力度与停顿模型。

## 回到历史版本

| 快照 | 主要变化 | 配套模型包 |
|---|---|---|
| [V7](https://github.com/MickeyWzt/real-time-midi-call-response/tree/piano-v7/integrations/motif-dialogue-web/browser) | 多声部接句、分层钢琴采样、力度和踏板 | `amt-piano-v7.zip` |
| [V8](https://github.com/MickeyWzt/real-time-midi-call-response/tree/piano-v8/integrations/motif-dialogue-web/browser) | 新增本地底模自动查找与复用 | `amt-piano-v7.zip` |
| [V9](https://github.com/MickeyWzt/real-time-midi-call-response/tree/piano-v9/integrations/motif-dialogue-web/browser) | 长句适配器、力度和停顿预测、可选 GPU 加速 | `amt-piano-v9.zip` |

这些标签按保存的源代码补录。切换版本后按对应目录的说明重新准备模型并构建。在同一工作目录中切换时，脚本会核对适配器和图的哈希。

## 从源码运行

在当前目录使用 Node.js 24 与 Python 3.11 或更高版本。先运行 `npm ci`。

### 本机已有底模

本机启动器会查找项目内的 `original/pytorch_model.bin`、Hugging Face 缓存和常用目录。底模是同一份 Stanford AMT Small。启动器完整校验 SHA-256，仅读取匹配文件，绑定 127.0.0.1。没有缓存时，可将 [amt-original.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-original.zip) 解压到当前目录。

```sh
python prepare_models.py --local
npm run build
python -X utf8 scripts/local_piano.py
```

`--local` 只准备小型计算图和适配器，跳过底模分片复制。用 `python -X utf8 scripts/local_piano.py --check` 验证安装。也可以在兼容浏览器的设置中授权查找文件。撤销关联会保留原文件。

安装了支持 CUDA 的 PyTorch 与 safetensors 且显卡有余量时，启动器可以在本机计算分数。浏览器仍负责采样和播放。显卡不可用时自动使用浏览器，运行中回退可能产生一次额外等待。可用 `--cpu-only` 跳过加速检测。

### 静态浏览器版

```sh
python prepare_models.py
npm run build
npm run preview
```

准备脚本使用 [模型包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/amt-piano-v9.zip) 与 [原始底模](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-original.zip)，逐项核对 SHA-256。可以通过 `--graph-zip` 和 `--original-zip` 指定已下载的压缩包。静态方式会另存 62 个底模分块。打开终端给出的地址，点击「开启 AI 对话」。首轮需要加载约 512 MB 的底模。电脑键盘、触屏、鼠标和 Web MIDI 均可输入。

执行 `npm run test:run` 检查乐句采集、复音播放和解码。参见[模型说明](../../../models/README.md)、[三角钢琴采样署名](public/piano/grand/credits.txt)及[数据来源和使用条件](public/model/Piano-NOTICE.md)。
