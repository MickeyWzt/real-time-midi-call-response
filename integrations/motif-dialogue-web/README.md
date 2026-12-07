# Motif Dialogue 网页版吉他接入

选择 `MFP Guitar` 后，网页会记录音高、力度和时值，显示按键反馈，并把乐句交给现有的 AI 对话模型。演奏者从声卡直通监听吉他，网页钢琴负责演奏 AI 回应。切换到普通 MIDI 键盘后，网页钢琴也会播放键盘输入。[接线与音频样例](../../docs/guitar-input.md)

本目录提供 Motif Dialogue 的 Web MIDI 接入补丁和回归测试。补丁适用于已经按输入设备和通道跟踪音符、通过 `feedback.press` 和 `feedback.release` 更新琴键的前端版本。[查看接入代码](guitar-input.patch) · [查看回归测试](guitarInput.test.ts)

## 应用到现有网页版

在 Motif Dialogue 网页工程根目录运行。下面假设两个仓库放在相邻目录，可将第一行替换为本机的实际路径。

```powershell
$integration = Resolve-Path '..\real-time-midi-call-response\integrations\motif-dialogue-web'
git apply --check "$integration\guitar-input.patch"
```

检查通过后，应用补丁并在网页工程中运行测试。已有吉他接入的版本可以用 `git apply --reverse --check "$integration\guitar-input.patch"` 核对当前实现。

```powershell
git apply "$integration\guitar-input.patch"
Copy-Item "$integration\guitarInput.test.ts" '.\src\session\guitarInput.test.ts'
npm.cmd run test:run -- src/session/guitarInput.test.ts
```

第一项测试将电吉他和键盘分别接入同一场会话，检查吉他音符进入模型、AI 回应发声，以及切换键盘后的监听。第二项测试核对 Windows、ALSA 和 IAC 的端口名，同时覆盖名字相似的其他乐器。
