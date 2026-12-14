# 浮音钢琴对照记录

[下载离线对听包](https://github.com/MickeyWzt/real-time-midi-call-response/releases/download/amt-models-v3/piano-listening.zip) · [训练流程](../../models/piano-training/README.md) · [运行钢琴](../../integrations/motif-dialogue-web/browser/README.md)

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
