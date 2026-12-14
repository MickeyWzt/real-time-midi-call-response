# 浮音钢琴 V7 · Motif Dialogue

左手按住和弦，右手弹旋律，松开最后一个键后等钢琴回答。选择原版、爵士或 CRD，再点「重答上句」，即可用同一句和同一随机种子比较。重新演奏会产生新种子。默认选择 CRD。

## 从源码运行

在当前目录使用 Node.js 24 与 Python 3.11 或更高版本。先运行 `npm ci`。

### 静态浏览器版

```sh
python prepare_models.py
npm run build
npm run preview
```

准备脚本使用 [模型包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/amt-piano-v7.zip) 与 [原始底模](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-original.zip)，逐项核对 SHA-256。可以通过 `--graph-zip` 和 `--original-zip` 指定已下载的压缩包。静态方式会另存 62 个底模分块。打开终端给出的地址，点击「开启 AI 对话」。首轮需要加载约 512 MB 的底模。电脑键盘、触屏、鼠标和 Web MIDI 均可输入。

执行 `npm run test:run` 检查乐句采集、复音播放和解码。参见[模型说明](../../../models/README.md)、[三角钢琴采样署名](public/piano/grand/credits.txt)及[数据来源和使用条件](public/model/Piano-NOTICE.md)。
