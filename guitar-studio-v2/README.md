# 浮音吉他工作室 V2 · 封存版

此版本用于回溯、对照与复现二代运行结果。三代工作独立进行。现场演奏、音色相似度和即兴表现仍有局限。最后的音高与收音调整属于实验结果，未经过现场验收。

## 版本对照

| 版本 | 保留的状态 |
| --- | --- |
| [一代](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v1) | 独立 Windows 下载 |
| [二代预览 1](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v2-preview.1) | Mac 初版和共享数据包 |
| [二代预览 2](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v2-preview.2) | 个人库、鼓机和同步伴奏 |
| [多轮校准对照](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v2-rig/guitar-studio-v2) | 两个新增模型，保留最后的音高实验之前的接句方式 |
| [二代封存](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v2-final) | 多轮校准、换和弦调整、连续音高和收音实验、同句声学诊断模块 |

对比时使用相同的公开练习、随机种子、模式和音量。用访客模式，避免引入不同的个人历史。旧版本与封存版可能共享本机个人库，建议关闭另一版本后再打开。

## Mac

从封存版下载完整的 Fuyin-Guitar-V2-Mac.zip，解压到新目录，双击「启动浮音吉他.command」。已有预览 1 或 2 完整包时可使用 Fuyin-Guitar-V2-Final-Update.zip。保留上层目录的音源与运行环境。启动器未经 Apple 公证。

## 从源码恢复

1. 选择上表中的 Git 标签，获取仓库中的 guitar-studio-v2 目录。用封存版或多轮校准版时，保留 studio 目录内的两个 npz 和 additional-models.json。
2. 从预览 1 下载 [guitar-v2-data.zip](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/guitar-studio-v2-preview.1/guitar-v2-data.zip)。整个 ZIP 的 SHA-256 应与 assets.json 的 zip_sha256 一致。将 models、examples、instruments 解压在本目录中，保留已有的说明文件。
3. 使用 Python 3.12，在本目录建立并启用 .venv，执行 `python -m pip install -r requirements.txt`。macOS 源码运行需 PortAudio。执行 `python check_install.py` 核对 135 个共享文件、两个新增模型、示例、网页回放和鼓机。无需打开麦克风。
4. 在激活的环境中执行 `python -m studio web`。Windows 也可双击「启动浮音吉他V2.cmd」。

个人录音、音乐库、训练语料、缓存和私人听评不在发布包内。共享资料的来源和许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。对照自己的琴时，请在个人音乐库新建乐手与琴，开启学习和历史校正，至少积累两条不同的清楚短句，下一次接句后点「听音色对照」。持续学习不能保证每一轮都更接近原声。
