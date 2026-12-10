# Motif Dialogue · 双手和弦接句

左手按住和弦时，右手可以继续弹旋律。松开最后一个键并停句后，浏览器里的 AMT 接下一句。每个输入音保留自己的起音和松键时间，回答中同一时刻的多个音会一起播放。模型可以回单音、和弦或多个声部。[乐句采集与播放](src/session/useDialogueSession.ts) · [AMT 解码](src/model/phraseDecoder.ts)

## 在本机运行

在当前目录执行以下命令。参考环境为 Python 3.12 和 Node.js 24.15。

```sh
npm ci
python prepare_models.py
npm run build
npm run preview
```

打开终端显示的本地地址，在「演奏设置」里连接 MIDI 键盘，然后点「开启 AI 对话」。电脑键盘也可以输入。弹完一句后，可切换「原版」「爵士」「CRD」并点「重答上句」，用相同的输入和随机种子比较。

准备脚本从 GitHub Releases 下载共约 478 MB 的原始权重和计算图，校验 SHA-256 后生成静态模型分片。已备好的分片可重复使用。推理在浏览器运行，本地服务器提供音符生成所需的全部模型文件。[三版模型与来源](../../../models/README.md)

如果已下载两个压缩包，可以在上面的准备步骤中指定文件路径。

```sh
python prepare_models.py --original-zip /path/to/amt-original.zip --graph-zip /path/to/amt-browser-graph.zip
```

## 与网站版本对应

浏览器乐句采集、AMT 解码、模型选择和复音播放取自 Motif Dialogue v6。原版使用冻结权重，爵士版和 CRD 伴奏版在相同底模上使用各自的适配器。GitHub 版默认使用项目内置的 Web Audio 合成钢琴。网站的 Autumn Piano 多重采样由独立的音色库提供。

运行 `npm run test:run` 可以检查同起和弦、分解和弦的时间差、长按低音和模型切换。[解码测试](src/model/phraseDecoder.test.ts) · [播放测试](src/session/useDialogueSession.test.ts)
