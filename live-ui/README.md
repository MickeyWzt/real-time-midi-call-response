# Music Dialogue Live

[English quick start](#play-and-compare) · [产品网站](https://mickeywzt.github.io/real-time-midi-call-response/) · [技术文档](../RESEARCH.zh-CN.md)

看到 **Piano only** 时，键盘可以发声，但 AI 尚未加载。在 **Settings** 中加载 AMT Small。显示 **Ready** 后点击 **Demo**，或者点 **Start**，在 **Listening** 时自行演奏并松开所有琴键。

[打开新版钢琴 / Open the live piano](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/) · [V9 模型与研究说明](../integrations/motif-dialogue-web/browser/README.md)

沿用 Hstonell0211-beep 的 [Music Dialogue 界面](https://github.com/MickeyWzt/real-time-midi-call-response/commit/9b7f805e1d4efb95eff9f32139b1a81638e334e5)。键盘、MIDI 和模型回答共用 Music Dialogue Piano 的音频引擎、三层力度采样和音色选择。初始卷帘是静态预览。点击 **Demo** 后，程序只演奏预设的蓝色输入，红色回答由当前模型现场生成。默认选中 **Custom（特调版）**。

## 第一次使用

1. 打开右上角设置。浏览器会先检查本站缓存和曾经授权的模型。已有 AMT Small 时，用 **Find folder** 授权项目、模型缓存或解压后的目录，或用 **Open file** 直接选择 `pytorch_model.bin`。选文件只在当前页面有效。模型和演奏数据留在本机。
2. 没有底模时可点 **Download 512 MB** 从 Stanford 的公开模型库分片下载。也可以解压 [amt-original.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-original.zip)，选择其中的 `original/pytorch_model.bin`。四版共用这一份底模。未加载时可自由弹琴，状态为 **Piano only**。
3. 同按 A、D、G 弹出 C 大三和弦，或按住左手和弦继续弹旋律。松开全部琴键，等待回答。可以选择 MIDI input，使用力度和 CC64 踏板。拖动卷帘下方分隔条调整键盘高度，双击恢复。
4. 左上角可以切换 **Custom（特调版）**、**CRD · V9**、**Jazz** 和 **Original**。有上一句时，切换会保留演奏与随机种子，自动重答。也可以在设置里切换 **Model**，再点 **Re-answer last call**。**Loop reply** 原样循环已经生成的回答。按 Esc 或红色停止键可结束并清除本轮接句。模型没有产出可用音符时，界面会标明 **Motif fallback**。

特调版用配对的钢琴问答示范进一步微调了短句和长句两个适配器。特调版和 CRD · V9 都将输入时长按 10 毫秒取整，短于 4 秒走短句模型，达到 4 秒走长句模型。CRD · V9 保留原来的 V8 短句和 V9 长句适配器。四版共用底模、钢琴音色和力度、断句、踏板处理。

## 本机启动

有完整仓库、Python 3.11+ 和底模即可直接双击本目录的 `start-live.cmd`，或在仓库根目录运行以下命令。

```sh
python -X utf8 live-ui/start_live.py --check
python -X utf8 live-ui/start_live.py
```

本机入口只在 127.0.0.1 提供网页，先查找常用的 Hugging Face 缓存及仓库的 `original/pytorch_model.bin` 等已知位置，并校验 SHA-256。找不到时会提示并退出。默认使用随网页发布的浏览器推理。安装了 CUDA 版 PyTorch 和 safetensors、已准备独立适配器且 GPU 有余量时，可使用本机 GPU。加 `--cpu-only` 跳过 GPU 检测。

## Play and compare

Use the settings icon to locate your AMT Small folder or file, or download it once. Play A, D and G together for C major. Hold the chord while adding a melody, then release all keys. **Demo** plays a four-bar call and requests a live answer. The menu next to the title opens on **Custom**. Switching there replays the last call with a new answer using the same seed. In Settings, switch models and press **Re-answer last call** for a manual comparison. **Loop reply** repeats the completed performance. Drag the divider to resize the piano roll or double-click to reset it.

## Rebuild the static player

The Pages site serves the checked-in build in `docs/live-ui/`. Serve it over HTTPS or localhost. The source in `live-ui/` uses ES modules and a web worker. From the repository root with Node 24 run

```sh
cd integrations/motif-dialogue-web/browser
npm ci
npm run test:run
npm run build:live
```

The Live build verifies the six-variant ONNX graph in the checked-in `docs/live-ui/assets/` directory by SHA-256 and copies it to a temporary cache before replacing `docs/live-ui/`. Keep the released graph in the checkout. The standalone V9 graph only supports the three earlier choices. The 512,433,185-byte AMT Small checkpoint stays separate from both builds.

Credits include [Salamander Grand Piano V3 by Alexander Holm, CC BY 3.0](../docs/live-ui/piano/grand/credits.txt) and [V9 model notices and noncommercial terms for the MAESTRO-based adaptations](../docs/live-ui/model/Piano-NOTICE.txt).
