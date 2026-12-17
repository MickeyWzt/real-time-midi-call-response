# 浮音吉他工作室 V2 · Mac 试用版 2

[完整包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v2-preview.2/Fuyin-Guitar-V2-Mac.zip) · [旧版用户轻量更新](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v2-preview.2/Fuyin-Guitar-V2-Update.zip) · [保留的第一版](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v2-preview.1) · [接琴与启动](先读我.txt)

装过第一版可只下载轻量更新。退出工作室，把解压出的 **Fuyin-Guitar-V2-Update 整个文件夹** 放在原 Fuyin-Guitar-V2-Mac 里面，双击更新目录里的启动文件。它复用旧版音源、模型和运行环境，请保留原目录。打开上一级的启动文件仍可使用第一版。

## 这次试什么

1. 在鼓机中选择节奏型，点按测速或直接输入 BPM。进入现场合奏后勾选鼓机，可调节鼓和吉他的独立音量。
2. 选择「我弹旋律，AI 同步伴奏」。有鼓机时共用拍点，关闭鼓机后从设定速度开始估拍。用耳机，弹出一段主旋律。第二把琴根据近期音高估计低音和短和弦，遇到停顿就留空。空格只暂停或恢复伴奏。此模式使用独立的清音吉他声部，复杂和弦、转调和自由速度可能判断错误。要听到原来那种整句回应，请选「等我弹完再回应」。
3. 需要回听时，开演前勾选保留合奏。停止后可回听最近 45 秒，保存最近最多 10 分钟及分轨。
4. 在个人音乐库为同一乐手的不同吉他或效果器各建一组。乐手最近 64 段有效演奏用于估计重音、持音和扫弦宽度。每组最近 32 段有效参考用于估计拾音器与音色修正。跨场音色跟随是试用项，默认关闭，可在该分组内开启。手动音色或本场锁定优先。

新启动默认访客。建档后自动收录现场演奏，同步伴奏按停顿或约 12 秒分段。导入学习单独开启。库内原声为 16 位 FLAC，合计上限 256 MiB，达到上限后仅记特征。只删除库内记录不会清除已导出的文件。Mac 个人库位于 `~/Library/Application Support/Fuyin Guitar/music-v1.sqlite3`，同一系统账户可访问，内容不会随版本更新上传。应用内可删除单段、重置音色、删除分组或切回访客。

本版使用本地统计进行个性化。59 段电吉他验证音频的重复模拟中，跨场拾音器切换从 11 次降到 4 次，整体频谱平均绝对误差从 5.181 增至 5.213 dB。音色一致性与相似度需分开判断。高音、换把、复杂扫弦仍可能不自然。实际吉他、外部声卡、往返延迟与盲听偏好需另行验证。

## 在 Mac 上使用

完整解压下载的 Mac ZIP。双击 **启动浮音吉他.command**。同时包含 Apple 芯片和 Intel 两套运行环境，首次仅在本目录展开所需的一套。仅本机访问，默认不开麦克风。先选练习曲并按空格，再接耳机与声卡，进入 **现场合奏**。输入与输出选择 Core Audio，选对吉他通道。若没有声音，请检查 [Mac 麦克风权限](https://support.apple.com/zh-cn/guide/mac-help/mchla1b1e1fe/mac)。

启动器未做 Apple 公证。请核对来源与校验值，按 [Apple 关于未识别开发者的说明](https://support.apple.com/zh-cn/guide/mac-help/mh40616/mac) 决定是否打开。不需要关闭系统安全保护。退出时在终端按 Control+C。保留已保存的 takes 后，可以移走整个目录。

## 从源码运行

GitHub 自动附带的 Source code 压缩包没有模型。可从[第一版下载数据](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v2-preview.1/guitar-v2-data.zip)，解压到这个目录，使 models、instruments、examples 与 studio 同级。使用 Python 3.12 和 requirements.txt 中的依赖运行 `python check_install.py` 及 `python -m studio web`。数据清单见 [assets.json](assets.json)。独立包可以运行 `./启动浮音吉他.command --check`，它会校验资产、载入音源、核对 11 条示例、本机网页、临时个人库和模拟伴奏，不会打开麦克风。

This is a local, audio-in/audio-out guitar preview for Apple silicon and Intel Macs. Extract the entire Mac ZIP, open the command file and keep Terminal running. The runtime is included. The test checks local playback files, not the physical interface. [Credits](THIRD_PARTY.md).
