# 浮音钢琴 V8 · Motif Dialogue

左手按住和弦，右手弹旋律，松开最后一个键后等钢琴回答。选择原版、爵士或 CRD，再点「重答上句」，即可用同一句和同一随机种子比较。重新演奏会产生新种子。默认选择 CRD。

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

### 静态浏览器版

```sh
python prepare_models.py
npm run build
npm run preview
```

准备脚本使用 [模型包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/amt-piano-v7.zip) 与 [原始底模](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v1/amt-original.zip)，逐项核对 SHA-256。可以通过 `--graph-zip` 和 `--original-zip` 指定已下载的压缩包。静态方式会另存 62 个底模分块。打开终端给出的地址，点击「开启 AI 对话」。首轮需要加载约 512 MB 的底模。电脑键盘、触屏、鼠标和 Web MIDI 均可输入。

执行 `npm run test:run` 检查乐句采集、复音播放和解码。参见[模型说明](../../../models/README.md)、[三角钢琴采样署名](public/piano/grand/credits.txt)及[数据来源和使用条件](public/model/Piano-NOTICE.md)。
