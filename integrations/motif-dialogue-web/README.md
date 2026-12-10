# Motif Dialogue 网页版吉他接入

键盘演奏者可以直接运行支持双手和弦与旋律的浏览器版本。[双手和弦接句](browser/README.md)

选择 `MFP Guitar` 后，网页会记录音高、力度和时值，显示按键反馈，并把乐句交给现有的 AI 对话模型。演奏者从声卡直通监听吉他。网页将回应音符发到 `MFP Guitar Reply`，由本地吉他桥用原句采样发声。回应的电平跟随拨弦力度，可在吉他桥上用 `--reply-gain-db` 调整。普通键盘使用网页钢琴。[接线与音频样例](../../docs/guitar-input.md)

两个补丁适用于已经按输入设备和通道跟踪音符、通过 `feedback.press` 和 `feedback.release` 更新琴键的前端版本。[吉他输入](guitar-input.patch) · [同音色回应](guitar-reply.patch) · [回归测试](guitarInput.test.ts)

## 应用到现有网页版

在 Motif Dialogue 网页工程根目录运行。下面假设两个仓库放在相邻目录，可将第一行替换为本机的实际路径。

```powershell
$integration = Resolve-Path '..\real-time-midi-call-response\integrations\motif-dialogue-web'
git apply --check "$integration\guitar-input.patch"
```

首次接入时，检查通过后执行下一行。已经安装第一版吉他输入的工程可直接从第二段的回应补丁开始。

```powershell
git apply "$integration\guitar-input.patch"
```

应用回应补丁后将测试放到网页工程，并运行测试。

```powershell
git apply --check "$integration\guitar-reply.patch"
git apply "$integration\guitar-reply.patch"
Copy-Item "$integration\guitarInput.test.ts" '.\src\session\guitarInput.test.ts'
npm.cmd run test:run -- src/session/guitarInput.test.ts
```

测试覆盖吉他音符进入模型、回应 MIDI 的按下和释放、切回键盘后的钢琴监听、各平台端口名称，以及回传端口拔除和重叠同音的处理。
