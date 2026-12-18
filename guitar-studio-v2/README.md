# 浮音吉他工作室 V2 · 音色与伴奏对照版

本节点保留最后一次连续音高实验之前的多轮音色校正和伴奏模型。前一版见 [预览 2](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v2-preview.2)。

从 [预览 1](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v2-preview.1) 下载 guitar-v2-data.zip，按 assets.json 核对 SHA-256，将 models、examples、instruments 解压到本目录。另两个模型在 studio 中，由 additional-models.json 校验。用 Python 3.12 创建虚拟环境、安装 requirements.txt 后运行 python check_install.py，再运行 python -m studio web。macOS 使用源码时需要本机 PortAudio。
