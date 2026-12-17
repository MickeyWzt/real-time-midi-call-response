# 练习与对照录音

点选后只把 input.wav 传给演奏引擎。reply.wav 是保留的第一版回答，供听辨；performance.json 只保留时间、模式与序号。对照用的旧回答曾对同一条原句做裁切、移调、重排和频带处理。dance 是第二版加入的原句，没有第一版留档。四段私人录音只从作者电脑工作目录读取，不随练习库分发。

* **groove** 取自 Sebastian Murgul、Johannes Schimper 和 Michael Heizmann 的 [Klangio-GST-MM-2025](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/dataset/klangio-gst-mm-2025/recording_2027_line.wav) 开发集线路录音的 0.43 至 7.69 秒，剪去上一句余音，淡入淡出和调电平。见 [Apache 2.0 原文](Klangio-LICENSE.txt)。
* **dance** 取自 Marios Glytsos、Christos Garoufis、Athanasia Zlatintsi 和 Petros Maragos 的 [GuitarDuets](https://zenodo.org/records/12802440)，Real/Tango 1/guitar1.wav 自第 14966 个采样点起 7.60 秒，调电平及尾端淡出。
* **fingerstyle** 取自 Qingyang Xi、Rachel M. Bittner、Johan Pauwels、Xuzhou Ye 和 Juan Pablo Bello 的 [GuitarSet](https://zenodo.org/records/3371780) 开发集 04_SS3-84-Bb_solo_mic.wav 前 7.10 秒，末端淡出。
* **bend、electric** 来自 Hegel Emmanuel Pedroza Villalobos、Termeh Taheri、Wallace Abreu、Ryan M. Corey 和 Iran R. Roman 的 [Guitar-TECHS](https://zenodo.org/records/14963133)。第一段取 P1_techniques/audio/directinput/directinput_Bendings.wav 第 1 通道前 1.32 秒，尾端淡出。第二段取 P1_chords_Set4_maj.wav 的[镜像](https://huggingface.co/datasets/ryangowe/guitar-chord-mix/tree/4448053ced18e67a9f66bfab47ac2de3cc0b4521/clips/guitar-techs)前 1.03 秒，幅度乘 3。
* **drive、rapid、double、triple、string-skips、eight-strokes** 用 Hegel Pedroza、Gerardo Meza 和 Iran R. Roman 的 [EGFxSet](https://zenodo.org/records/7044411) [单弦镜像](https://huggingface.co/datasets/taohu/egfxset/tree/6b50483af117fb0f6066e9a844beb0705123674c)制作。原句按指定速度排列真实单音，经调电平、变调和混音处理。快速扫弦间隔为 125 毫秒，double 与 triple 含程序生成的推弦轨迹。它们用来检查响应，不计为真人演奏。

除单独标明的 Klangio 外，以上录音和改编均为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，原作者没有为产品背书。
