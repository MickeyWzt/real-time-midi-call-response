# 浮音吉他 V3 · 示范学习预览 3

[扩展下载与试听](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.3) · [预览 2 运行环境](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2)

### 试弹

1. 先完整解压预览 2，启动一次再退出。已经装好预览 2 的用户可以跳过这一步。
2. 解压 Fuyin-Guitar-V3-Study.zip。把整个 Fuyin-Guitar-V3-Study 文件夹放进预览 2 的文件夹，与 fy、models 并列。保留原文件。
3. 在扩展文件夹内双击「启动示范学习版.cmd」（Windows）或「启动示范学习版.command」（Mac）。启动器未签名，Mac 未经公证。
4. 按 3 运行离线检查，按 4 用公开样例生成 takes 目录下的新合奏。按 2 选声卡、通道和音量。戴好有线耳机，调低音量，按 1 再确认开始，回车结束。
5. 现场两耳同时播放尼龙弦 AI，自己的琴请用声卡直接监听。现场不写录音，不提供扬声器回声消除。可按原入口随时切回预览 2。

### 在听什么

可以先弹四小节和弦，再切成旋律，留一处短停顿，再开始下一句。听切换时 AI 是否抢了旋律，以及停顿时它接得是否自然。长段留白、突然变速和切分节奏仍可能误判。

每 40 毫秒接收一块音频，结合已听到的起音与 AI 已安排的拨弦，估计两把琴最近有多密。原有神经网络负责提供音乐动作。实验层会推迟部分拥挤时刻的出手，并调整强弱和时值。旋律记忆和角色切换使用已有实验策略。没有从混音中推断出两位琴手的独立谱子。软件回放无法测出实体声卡延迟。

### 开发

源码运行需要预览 2 的 assets 目录和项目依赖。进入 guitar-studio-v3，执行 python -m duo_lab.reference_live --check 或 python -m duo_lab.reference_live --demo。运行 python packaging/style_kit.py 生成小扩展。源码中的 fy/live.py 和 fy/music.py 含实验入口，扩展只在自己的进程载入它们。

可用自己的两段或更多演奏执行 python -m duo_lab.train_style first.wav second.wav --out local.npz，使用一个新的输出文件名。脚本报告按整段留出的预测误差。通过 Style.load(path) 和 StyleDuet(style=...) 使用新参数。训练代码仅供开发者使用，普通试弹无需训练。

发布包内 style.npz 只包含节奏分类和力度、衰减回归系数，以及用于采样和密度估计的汇总参数。原始示范、文件标识、逐次演奏记录及复刻时间表均不随包分发。

### 试听署名

随预发布提供的 16.65 秒对照音频取自 GuitarDuets 的 Real/test/demo6/guitar1.wav。两次选取同一段 10 至 18 秒，先播放合奏实验 01，再播放示范学习实验 03，相隔 0.65 秒。重采样、叠加生成的吉他、剪辑、淡入淡出、匹配响度并双声道居中。演奏分轨可能存在串音。

GuitarDuets, Marios Glytsos, Christos Garoufis, Athanasia Zlatintsi, Petros Maragos. https://doi.org/10.5281/zenodo.12802440 · CC BY 4.0 https://creativecommons.org/licenses/by/4.0/

Meta Nylon Guitar, Meta Creative Audio. https://github.com/facebookincubator/Meta-open-sound · CC0 1.0. 预览 2 内置样例与其余资源见原包 credits.txt。
