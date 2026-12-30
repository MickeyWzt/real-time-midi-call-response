# Music Dialogue · 技术迭代与实验复现

[中文首页](README.zh-CN.md) · [English](RESEARCH.md) · [钢琴微调](#钢琴微调) · [吉他系统](#吉他系统) · [复现原始研究](#复现原始研究) · [论文 PDF](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)

Music Dialogue 用 MIDI 实现钢琴乐句问答，用连续音频实现吉他合奏。第一篇论文研究钢琴系统何时接入、怎样控制回答的结构。后续工作分为两条路线，分别训练钢琴模型的适配器和吉他合奏的交互网络。下文按版本说明各项测试用了什么材料、测量了什么，以及结果适用于哪些场景。

## 冻结钢琴模型的研究

**[Adapting a Frozen Anticipatory Music Transformer for Turn-Based MIDI Call-and-Response](paper/Real_Time_MIDI_Call_and_Response_Generation_Using_Autoregressive_Transformers.pdf)**  
Wang Zitong、Hu Sitong · [论文源码](paper/) · [v1.2.0 发行版](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/v1.2.0) · [Zenodo 存档](https://doi.org/10.5281/zenodo.22241768)

琴手在乐句中间也会停顿。AI 过早接入会打断演奏，等待过久又会影响乐句之间的衔接。第一版保持 Anticipatory Music Transformer（AMT）的权重不变，在模型外部控制乐句的结束判断、回答生成与播放。

系统根据 MIDI 事件的时间间隔判断句尾。遇到停顿时可以提前生成候选回答，琴手继续弹奏时就丢弃候选。系统还会约束回答的音域和长度，确认交接后再安排 MIDI 播放。

### 论文测量了什么

| 问题 | 实验设计 | 结果 |
| --- | --- | --- |
| 外部控制是否改变了回答的结构？ | 用统一评分规则评估 Call100 的 27,000 条试验记录。 | 平均结构合规分从 0.560968 提升至 0.732610。基于动机的基线方法仍比受控 AMT 高 0.020072。 |
| 系统是否减少了过早接入？ | 各条件合计 2,000 条句尾回放记录。比较两种方法时均使用同样的 100 条乐句，时限为 2 秒。 | 固定等待 800 毫秒时有 50 次提前判停，自适应方法有 34 次。实验用最后一个松键事件近似表示句尾。 |
| 第一条生成事件能否更早就绪？ | 18,000 条调度回放记录。 | 让生成与等待重叠 150 毫秒后，估算的等待下界从 101.543 毫秒降至 86.545 毫秒。测量在 MIDI 发送前结束。 |

论文的结论只适用于冻结模型的实验。听众偏好、后续钢琴适配器和吉他系统均在该研究范围之外。

<details>
<summary><strong>统计方法、消融实验与指标定义</strong></summary>

- **结构。** 原始 A0 和受控 A6 来自同一批设定随机种子的试验，采用 `structural_compliance_v1.1` 重新评分。平均差为 +0.171642，按输入乐句分组的自助法 95% 置信区间为 [0.157901, 0.185151]。
- **回答与输入的关联。** 先比较配对与错配输入，再计算受控版与原始版的差值。起音分布的差值为 +0.020016 [0.006927, 0.033105]，相邻音程组合的差值为 −0.096715 [−0.113257, −0.080172]。按输入乐句逐一剔除并重建对照库，采用刀切法计算区间。对不同来源赋予相同权重后，两项指标的变化方向保持不变。排除同一来源簇的其他回答后，差值依次为 +0.020266 和 −0.096742，旋律轮廓的结果仍不明确。
- **消融。** A0 至 A6 合计 63,000 条记录，其余组成项的得分从 0.558971 提升至 0.676704。A3 每次都有输出，因此 A4 在 9,000 次试验中未调用整句回退。两版输出逐字节一致。41.24% 这一比例指单个事件的修复。
- **句尾判断。** 自定义指标 PS-F1 对过早接入额外计罚。自适应方法为 0.619 [0.523, 0.711]，固定等待为 0.500 [0.400, 0.590]。成功接入计为 TP，提前接入计入 FP，同时也与迟到、漏判一同计入 FN。
- **播放调度。** 按输入乐句分组后，平均缩短 14.999 毫秒 [10.152, 20.494]。未达到 80 毫秒就绪目标的比例从 20.744% 降至 5.244%。回放结果只反映调度变化，无法据此判断 AMT 本身的解码速度。

</details>

## 钢琴微调

低秩适配（LoRA）保持 AMT Small 的基础权重不变，只训练少量附加参数。[音乐问答数据集 CRD](https://github.com/hu-music/Call-Response) 提供基于 [POP909](https://github.com/music-x-lab/POP909-Dataset) 人工标注的问答乐句。[MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) 提供真人钢琴演奏。训练程序把相邻片段当作音乐接续的示例，演奏者并未将这些片段标注为问答。

### 从单旋律到多声部伴奏

早期 CRD 适配器只使用旋律。V6 以 10 毫秒为单位保留同时发声的音符、各音符的独立时值及低音与高声部的重叠。两次训练使用相同的 512 首训练曲目、数据划分、声部角色编号和 256 个优化步骤。两版均在 12 个注意力层的 QKV 投影中使用秩为 8、缩放参数 alpha 为 16 的 LoRA。加入伴奏后，训练所用的音符事件序列更长。

在 60 条留出的完整乐谱回答上，平均每个词元的负对数似然从 2.135 降至 1.984。在单旋律参考回答上，该值从 2.146 升至 2.441。数值越低，表示模型给参考序列分配的概率越高。两套测试材料各有更适合的版本。详见 [V6 模型与评测](models/README.md)。

### V7 与 V8

V7 从 V6 伴奏适配器继续训练。后两轮的对照样本由程序构造，同时穿插练习样本以保留已有能力。训练没有使用听众评分。

| 训练步骤 | 规模 | 方法 |
| --- | --- | --- |
| [学习接续](models/piano-training/train_piano_response.py) | 6,107 条样本 | 给定开头的乐句，让模型预测参考回答。 |
| [减少原样复述](models/piano-training/train_piano_dialogue.py) | 1,664 组对照 | 让模型优先选择参考回答，减少对输入旋律的机械复制。允许低音或内声部重复。 |
| [适应时间偏差](models/piano-training/train_piano_timing.py) | 1,120 组对照 | 轻微错开输入音符的起音时间并改变按键时长，模拟手指落键与松键的差异，保留原有参考回答。 |

V8 沿用 V7 的 ONNX 计算图和演奏参数。新增的本地启动器可以查找、校验并复用已经缓存的 AMT 底模。

### CRD · V9 与当前默认的特调版

为长句训练的候选模型在回答短句时偶尔会漏掉伴奏或高声部。V9 保留 V8 的短句适配器，另外使用 2,040 组训练样本和 1,280 组程序构造的偏好对照训练长句版本。部署时，对同一训练过程中的三个检查点取对应 LoRA 参数的平均值，得到长句适配器。V9 还更新了力度和停顿处理，并保留 V7 的踏板模型。

在线钢琴默认使用**特调版（Custom）**，通过成对的钢琴问答示范进一步微调长句和短句适配器。特调版和 CRD · V9 都先把输入时长四舍五入到 10 毫秒，**达到 4 秒**时使用长句适配器，更短的输入使用短句适配器。用户还可以选择 Jazz 与 Original。四种模式共用一份 AMT Small 底模，在浏览器本地运行。

### 各版本的测试结果

**V6 与 V7。** 使用 9 个开发输入，每个输入测试 6 个随机种子。其中，低音持续时上声部仍有变化的检查项从 22/24 提升至 24/24。另取 6 个留出的真人演奏片段，两版都只有 2 个符合双声部条件。这些检查衡量乐谱结构。

**V8 与 V9 的应答时间。** 在同一台电脑上用 Edge 模拟 MIDI 输入，各测试 18 轮。从最后一次松键到首次调用 Web Audio 播放，**V8 的中位数为 1,088 毫秒，V9 为 607 毫秒**。各轮运行负载有变化。计时包括句尾判断和模型推理，未计入首次加载、实体 MIDI 输入、声卡和扬声器。当前特调版未参与这组测试。

**乐谱与演奏力度。** 78 组同输入、同随机种子的对照中，按 10 毫秒对齐后，53 组短句都保留了音高、起音和时值，25 组长句的乐谱均有变化。在留出的 MAESTRO 片段上，力度平均绝对误差从 10.60 降至 10.39。在 CRD 多轨样本上则从 7.91 升至 8.27。这组比较尚无独立听众偏好数据。

[训练流程](models/piano-training/README.md) · [模型文件](models/README.md) · [评测记录](results/piano-dialogue/README.md) · [逐轮时间](results/piano-dialogue/latency.csv) · [配对测试](results/piano-dialogue/comparison.csv) · [在线钢琴源码](live-ui/)

## 吉他系统

普通吉他提供连续音频。系统需要先从声音中识别演奏动作，再决定如何回应。合奏模型预测下一次弹奏，扒谱系统识别已经演奏的音符，重弹实验则比较两个演奏器如何呈现同一份乐谱。三项任务分别评价。

| 阶段 | 主要变化 |
| --- | --- |
| [V1](guitar-studio/) | 将一次扫弦中相隔很短的多个音归为同一个动作，重新组合录音中的声音，在琴手弹完后接下一句。 |
| [V2 封存版](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v2-final) | 在轮流问答的基础上增加同步伴奏、鼓机和本地练习库。该版本保留了 Mac 原型和独立的实验记录。 |
| [V3 预览 1–2](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.2) | 支持边听边合奏。琴手扫和弦时，第二声部可以加入旋律。琴手独奏时，第二声部可以转入低音伴奏。预览 2 调整了试听混音。 |
| [V3 预览 3](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.3) | 通过示范控制音符密度、力度和余音。 |
| [V3 预览 4](https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/guitar-studio-v3-preview.4) | 集成两种现场模式和离线扒谱重弹。第二把吉他可以跟随琴手停下，也可以在约两秒停顿后接过主奏。较长的休止有时会误触发接力。 |

### 实时合奏

V3 交互网络包含 **211,010 个参数**，使用 100 组 GuitarSet 和 21 组 GuitarDuets 配对录音训练，共约 98 分钟。GuitarSet 的两个声部由同一位琴手分次录制。GuitarDuets 收录了真人二重奏，起音标签通过音频分析估算。

单向 GRU 每次读取 40 毫秒的琴手音频和系统已经播放的声音。交互网络预测未来 40–120 毫秒内的起音、密度、力度、时值和音级。系统结合节奏估计、乐句建模与指法约束，决定下一次如何拨弦。

[合奏测试](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/reports/test.json)用原录音固定各自声部的历史，比较三种输入条件。下表列出各组录音的起音平均精确率（AP）均值，数值越高，表示越能把可能出现起音的时刻排在前面。

| 测试集 | 双方声部 | 只听自己 | 对方声部延迟 1.6 秒 |
| --- | ---: | ---: | ---: |
| GuitarDuets，8 组 | 0.543 | 0.506 | 0.452 |
| GuitarSet，05 号琴手，30 组 | 0.428 | 0.442 | 0.406 |

加入对方声部后，GuitarDuets 上的平均分提高，GuitarSet 上略有下降。AP 评测没有加入最终演奏约束。后续调整等待阈值时听过部分测试样本，下一次整套系统的独立评测需要新材料。

### 自动扒谱与重弹

**离线扒谱。** 一位未参加训练的 GuitarSet 琴手提供了 30 条独奏录音。按一对一方式匹配音符，要求音高相同且起音误差不超过 50 毫秒。2,179 个标注音中有 2,036 个匹配成功，漏掉 143 个，另有 125 个多出的预测音。**音符 F1 为 93.82%**。50 毫秒是评分容差。很轻的音和密集扫弦仍难识别。

**同谱重弹。** 演奏器 06 和 07 使用同一份自动扒谱结果。有声时段的平均响度误差从 6.43 dB 降至 6.05 dB，27 条录音改善，3 条退步。该比较排除了额外使用目标录音力度信息的练习模式。主测试只覆盖一位新琴手，尚无听众评分。

**运行时间。** 按实际时间回放时，低延迟模式下 12,773 个音频块中有 5 个未及时就绪，由缓冲补上。稳定模式增加了 40 毫秒等待，4,598 个块均按时就绪。40 毫秒的处理块长度和预测时间窗描述的是软件内部的工作方式。从实际拨弦经过声卡到耳机出声的总延迟仍待测量。

[V3 源码](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3) · [架构与训练](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/README.md) · [合奏语料](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/reports/corpus.json) · [合奏测试](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/reports/test.json) · [预览 4 结果](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/PREVIEW-4.md) · [音源和数据声明](https://github.com/MickeyWzt/real-time-midi-call-response/blob/guitar-studio-v3-preview.4/guitar-studio-v3/credits-07.txt)

## 复现原始研究

以下命令均在仓库根目录执行。原始 MIDI 工作室与[当前在线钢琴](https://mickeywzt.github.io/real-time-midi-call-response/live-ui/)使用不同的启动器。如需在本机使用新版钢琴，请阅读[运行说明](live-ui/README.md)。

<details>
<summary><strong>原始 MIDI 工作室与数字音频工作站的连接</strong></summary>

参阅 [Windows 配置](COLLABORATION_WINDOWS.md)或 [macOS 与 Logic 指南](MAC_DEMO.md)。Windows 建议使用 Python 3.12 和独立虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

创建 `Python_IN`、`Python_OUT` 等虚拟 MIDI 端口，然后启动本机工作室。

```powershell
python code/interface_backend.py --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000`，选择输入与输出前先确认设备名称。

```powershell
python code/live_call_response.py --list-ports
```

使用命令行演奏时，请把示例端口改为本机端口。

```powershell
python code/live_call_response.py `
  --backend amt `
  --model-id stanford-crfm/music-small-800k `
  --input-port "Python_IN" `
  --output-port "Python_OUT" `
  --monitor-input `
  --latency-mode fast `
  --musical-control `
  --live-stop-on-target-notes
```

</details>

<details>
<summary><strong>实验文件与数据来源</strong></summary>

复核原论文时请使用统一评分结果。早期版本存在标签错误，详情见 [v1.0.0 更正说明](results/call100_objective_search/LEGACY_NOTICE.md)。

| 主题 | 数据与核查记录 |
| --- | --- |
| 乐句与评分 | [Call100 公开清单](results/call100_dataset/call100_manifest_public.csv) · [评分规则](results/call100_harmonized_evaluation/score_spec.json) · [统一评分结果](results/call100_harmonized_evaluation/harmonized_trial_metrics.csv) |
| 主要比较 | [候选模型对比](results/paper_clustered_statistics/candidate_clustered_comparisons.csv) · [逐项消融](results/paper_clustered_statistics/ablation_clustered_stepwise.csv) · [延迟对比](results/paper_clustered_statistics/latency_clustered_comparisons.csv) · [分组统计报告](results/paper_clustered_statistics/report.md) |
| 句尾与调度 | [句尾测试](results/endpoint_benchmark_call100/endpoint_condition_summary.csv) · [延迟事件记录](results/call100_ablation_latency/latency_log_all_trials.csv) · [分条件延迟](results/call100_ablation_latency/latency_summary_by_condition.csv) · [预加载开关对比](results/call100_ablation_latency/preload_on_off_comparison.csv) · [调度回放来源](results/call100_ablation_latency/scheduler_replay_provenance.json) |
| 消融实验 | [消融试验指标](results/call100_ablation_latency/ablation_trial_metrics.csv) · [消融结果核验](results/call100_ablation_latency/ablation_validation_summary.json) |
| 与输入的关联 | [特征关联](results/call_response_association/candidate_association_summary.csv) · [关联对比](results/call_response_association/candidate_association_comparisons.csv) · [数据来源](results/call_response_association/provenance.json) · [来源分组敏感性](results/call_response_association/source_excluded_mismatch_sensitivity.csv) |
| 完整性与适用范围 | [评测完整性报告](results/evaluation_integrity_audit/integrity_report.md) · [运行复核](results/evaluation_integrity_audit/runtime_revalidation_20260816.json) · [早期听评说明](results/blind_listening_final/LEGACY_NOTICE.md) |

</details>

<details>
<summary><strong>验证与回归测试</strong></summary>

以下基础检查无需模型权重、MIDI 设备或生成文件。

```powershell
python -m pip install mido
python -m compileall code
python code/run_call100_objective_search.py --help
python code/run_call100_ablation_latency.py --help
python code/build_harmonized_call100_evaluation.py --help
python code/run_endpoint_benchmark.py --help
python code/test_evaluation_integrity.py
python code/test_endpoint_benchmark.py
```

如需核查输入与回答之间的关联分析，再执行以下命令。

```powershell
python code/analyze_call_response_association.py --help
python code/test_call_response_association.py
```

安装工作室可选依赖后，可以运行整套回归测试。

```powershell
python -m unittest discover -s code -p 'test_*.py'
```

重新生成全部结果需要 Call100 的 MIDI 输入及第三方权重。DOI 存档不包含批量生成的 MIDI、模型缓存、音色库、数字音频工作站、原始运行文件、参与者数据和访问凭据。

</details>

## 代码、数据与引用

[原始 MIDI 引擎](code/) · [浏览器源码](live-ui/) · [网页构建产物](docs/live-ui/) · [钢琴模型](models/) · [论文](paper/) · [实验结果](results/) · [网站文件](docs/)

吉他开发请使用 [V3 对应标签的源码](https://github.com/MickeyWzt/real-time-midi-call-response/tree/guitar-studio-v3-preview.4/guitar-studio-v3)。[主分支的吉他目录](guitar-studio/)保留 V1。[音频转 MIDI 接口](docs/guitar-input.md)将音符传入钢琴模型。

引用冻结 AMT 研究时，请使用对应的软件存档版本。[系列 DOI](https://doi.org/10.5281/zenodo.20838083)覆盖所有版本。[CITATION.cff](CITATION.cff) 提供相同的引文元数据。

```bibtex
@software{wang_hu_2026_realtime_midi_call_response,
  author = {Wang, Zitong and Hu, Sitong},
  title = {Adapting a Frozen Anticipatory Music Transformer for Turn-Based MIDI Call-and-Response},
  year = {2026},
  version = {1.2.0},
  doi = {10.5281/zenodo.22241768},
  url = {https://doi.org/10.5281/zenodo.22241768}
}
```

代码和文档采用 [MIT 许可](LICENSE)。使用 MAESTRO 训练的钢琴适配器和演奏参数遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。复用权重或录音前请查阅[第三方条款](THIRD_PARTY.md)与[钢琴模型声明](docs/live-ui/model/Piano-NOTICE.txt)。
