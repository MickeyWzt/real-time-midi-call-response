# Music Dialogue Piano · 钢琴对照记录

下列结果对应 V6 至 V9，未测量[当前网页钢琴](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/)的默认特调版（Custom）。[版本说明与完整测试范围](../../RESEARCH.zh-CN.md#钢琴微调)

[下载离线对听包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/piano-listening.zip) · [训练流程](../../models/piano-training/README.md) · [运行 V9 播放器](../../integrations/motif-dialogue-web/browser/README.md)

## 从 V6 到 V7

打开压缩包中的 `v7/listen.html`。每组先听一段输入，再听顺序随机的两种回答。双手伴奏、和弦与旋律、单键节奏、分解和弦都用种子 17，同一组使用相同采样和播放增益。试听页移除了推理等待。对听材料由自编输入生成，未收集真人偏好。

[旧版逐音记录](v6.jsonl) · [V7 逐音记录](v7.jsonl) · [结构指标](v7-metrics.json) · [参考回答的预测损失](v7-likelihood.json)

| 固定 CRD 输入的检查项 | V6 | V7 |
|---|---:|---:|
| 低音持续时上声部移动 | 22/24 | 24/24 |
| 和弦后至少出现一次三音齐奏 | 11/12 | 12/12 |
| 单旋律保持单声部 | 2/6 | 6/6 |
| 单键节奏仅使用一个音高 | 0/12 | 12/12 |

共 9 个开发用输入，每个 6 个种子。双声部指标要求两个不同的低音在 MIDI 60 以下至少重叠 80 ms，其间两个不同高音在 MIDI 60 或以上起音，间隔至少 80 ms。双手样例的输入输出音级分布重合度从 79.6% 降至 73.1%。在另外 6 个留出真人钢琴片段中，两版均只有 2 个满足双声部条件。这些检查只衡量结构和预测，不能推出听众偏好。

试听音色使用 Alexander Holm 的 [Salamander Grand Piano V3](../../integrations/motif-dialogue-web/browser/public/piano/grand/credits.txt)。许可为 [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。录音由选取、裁切、调整电平与重采样后的音色渲染。训练数据来源和使用条件见[研究说明](../../integrations/motif-dialogue-web/browser/public/model/Piano-NOTICE.md)。

## V8 复用本机模型

V8 与 V7 的 ONNX 图和演奏参数相同。新增的桌面入口会查找已缓存的底模，按 SHA-256 校验后在本机读取。浏览器也可以经授权关联文件。V8 沿用上面的 V7 固定输入记录。

## 从 V8 到 V9

打开对听包里的 `v9/listen.html`。先听双手长句，再听短句的旋律与伴奏力度。单独的 `v9/live-v9.wav` 保留一次模拟 MIDI 在本机的实际等待。`short/` 下两段录音依次为输入、V8、V9、未发布的长句候选。该候选在部分短句上丢失伴奏或高声部。

[逐轮延迟](latency.csv) · [54 组逐音记录](fixed.jsonl) · [78 组同输入同种子比较](comparison.csv) · [模型评估](v9-metrics.json)

| 本机模拟 MIDI | 轮数 | 中位数 | 最短至最长 |
|---|---:|---:|---:|
| V8 浏览器 | 18 | 1088 ms | 679–1470 ms |
| V9 浏览器 | 18 | 607 ms | 269–754 ms |
| V9 GPU | 18 | 547.5 ms | 290–668 ms |

同一台电脑和 Edge，每轮从收到最后一次松键开始，计至首个回答音调用 Web Audio 采样播放。运行负载有变化。统计包含判停和推理，排除首次加载、实体 MIDI、声卡与扬声器。显卡繁忙时强制 GPU 的早期实验最慢达 5380 ms。发布版会检查启动负载并支持浏览器回退。

按 10 ms 对齐，忽略同时起音的发送顺序。9 个固定输入的 48 组短句全部保留音高、起音和时值，音符力度平均绝对差 2.49。在另取的 24 组乐句中，5 组短句也保留相同乐谱。两批共 25 组长句均有乐谱差异。V9 浏览器与 GPU 在固定的 54 组中逐音一致。长短分界按输入总时长四舍五入到 10 ms 后是否达到 4 秒确定。

在留出的 MAESTRO 演奏中，句内力度相关由 0.520 升至 0.559，力度平均绝对误差由 10.60 降至 10.39。CRD 多轨的同项误差由 7.91 升至 8.27。以数据分段模拟句尾，1340 段钢琴片段中提前判停的片段数从 81 降至 71，60 段 CRD 多轨从 0 增至 1。长回答最后 40% 的音高负对数似然，MAESTRO 由 1.2773 降至 1.2606，CRD 由 1.0658 升至 1.0682。测试结果有得有失。尚无独立听众盲评或同条件真人演奏对比。
