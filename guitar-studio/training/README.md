# 训练和复测

日常接句只依赖 studio 和 models，以下工作在源码版进行。建议在项目副本中复跑。训练器会向当前副本的 models 与 reports 写出同名权重和训练历史，数据缓存使用 guitar-studio/data，补充录音沿用同级工作区的 tmp。若改了预处理方式，请用新的缓存目录做实验，避免混用旧特征。

## 数据、分组与复现范围

- [GuitarSet](https://zenodo.org/records/3371780) 的 annotation.zip 和 audio_mono-mic.zip 由 fetch_guitarset 按官方文件大小与 MD5 校验。00 到 03 号演奏者用于训练，04 号用于开发，05 号用于留出检验。每人 60 条。按相隔不超过 56 毫秒且没有重复弦的起音归组。
- [Klangio-GST-MM-2025](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e) 取 82 个有标注的演奏，每段的拾音器、手机、方向和和弦标注使用同一分组。检验集为所有 4xxx 编号的 27 段。其他组中尾号 004、009、014、019、024、027 为开发组，共 12 段，余下 43 段训练。fetch_strums 按该提交的文件长度和 Git blob 校验。这里使用其录音和标注，未复用该论文的网络权重。
- [Guitar-TECHS](https://zenodo.org/records/14963133) 经 audio/JAMS 镜像获取。训练用 P1 的 12 组音阶、单音和 4 组三和弦。补充检验使用 P1 和 P2 的其他 8 段和弦，与开发有相同演奏者。
- [EGFxSet](https://zenodo.org/records/7044411) 的 Bridge、Middle、Neck 拾音器各弦第 0、5、12 品共 54 个原始单音用于混音训练。Bridge-Middle 和 Middle-Neck 的第 2、7、15 品共 36 个单音不用于更新网络参数，部分曾用于诊断。多声部检验使用新的混音种子，不能代表真人同步推弦。另取 6 组效果器共 144 个采样检查单音和音色。
- 补充的 [rodriler 原声木吉他和弦](https://huggingface.co/datasets/rodriler/isolated-guitar-chords/tree/07371b25b9cdd830638c4ffd5ed8b8a150d7f696/data/Test)用于开发。例如削波后没有起音的两个文件用于排查延音恢复。supplement.json 记录 190 个文件的来源、长度和 SHA-256，锁定的是本次检验的实际文件。
- [IDMT-SMT-Guitar](https://zenodo.org/records/7544110) 只用于本机技术回归。check_techniques 用 dataset2 中 AR、FS、LP 的 G_V_bending 和 V_vibrato_slow-fast 各三对 WAV/XML，放在 data/raw/idmt_eval。G_V_slide 的三对文件放在同级工作区 tmp/guitar-tone。原始文件需遵守上游使用条件，未打入独立包。

模型、脚本、抽样参数和汇总均在工作区。训练时使用 CUDA 上的 PyTorch 和独立 Python 3.12 环境。不同数学库、显卡、优化器和执行顺序可能引入细小差别，不保证重新训练的字节哈希相同。本目录保留了历史对照使用的[旧版识别器](reference/README.md)。详见[复核记录](../reports/验证.md)。

## 准备

从 guitar-studio 目录运行。安装 GPU 版 PyTorch 时应选择与本机驱动匹配的发行版。推理所需的环境和训练环境可分开。

```powershell
python -m venv .train
$py = '.train\Scripts\python.exe'
$env:PYTHONIOENCODING = 'utf-8'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -m pip install -r training/requirements.txt
& $py tools/fetch_assets.py
& $py -m training.fetch_guitarset
& $py -m training.fetch_strums
& $py -m training.fetch_supplement --download --with-acoustic
& $py -m training.fetch_effects
& $py -m training.corpus
```

已有录音时，去掉 fetch_supplement 的 --download 即可只校验缓存。公开镜像可能改变目录或访问方式，脚本会拒绝哈希不匹配的补充文件。下载脚本可通过 --proxy 显式传入代理。运行工作室本身不需要这些下载。

## 生成特征和训练

```powershell
& $py -m training.cache --sim 630
& $py -m training.texture_data --tasks 128
& $py -m training.hand_data --sim 465
& $py -m training.brush_data --sim 670
& $py -m training.phrases
& $py -m training.fit_ear --epochs 44 --width 96 --future 6 --seed 11871
& $py -m training.fit_ear --future 1 --width 72 --name contact --epochs 38 --seed 432052
& $py -m training.fit_texture
& $py -m training.fit_hand --epochs 58
& $py -m training.fit_brush --epochs 41
& $py -m training.fit_phrasing --test
```

contact 与 ear 在相同的 57,727 个标注实例上训练，区别是可用的未来上下文。两路采集和构造样本都计入这个训练量。strings、hand、brush 的训练单位分别为短音频片段和动作窗口。phrasing 使用 283 条序列、30,064 次动作过渡，每次真实演奏只计一次。验证集用于选择权重，fit_phrasing 的 --test 在选择完权重后报告留出序列结果。用同一个留出集调参后应另找新数据检验。

## 复查

已有本次模型和数据时，可直接从这里开始。运行完整声卡注入前先阅读 tests/check_stream.py。它只针对本机 Realtek WASAPI 输出设置时钟，设备收到全零，不打开输入。

```powershell
& $py -m unittest discover -s tests -p 'test_*.py' -v
& $py -m training.check_notes
& $py -m training.check_techniques
& $py -m training.check_effects
& $py -m training.check_voice
& $py -m training.check_polyphony --held
& $py -m training.score --cases random
& $py -m training.check_guitarset test
& $py -m training.compare_bridge --split fast
& $py -m training.compare_bridge --split test --jobs 2
& $py -m training.audit_chords
& $py -m training.recheck_reserved --jobs 2
& $py -m tests.test_rolling
& $py -m tests.check_stream --examples acoustic eight-strokes bend string-skips rapid groove drive double triple
& $py -m tests.check_stream --manual --examples bend rapid groove
```

旧版对照仅在 compare_bridge 中从 training/reference 读取旧吉他识别器，使用相同的单声道浮点信号。export_examples 可直接使用发布资源包中的原句和上版回应。recheck_reserved 逐文件对比已有报告中的每个计数，复核原有成绩时先保留原报告。tests/check_ui.py 需要单独安装 Playwright 和 Edge，以静音方式测试页面，现场环节使用模拟音频驱动，报告在 reports/ui.json。

## Windows x64 独立包

运行环境来源见 [THIRD_PARTY](../THIRD_PARTY.md)。在 .venv 中安装相应版本，把官方 python-3.12.10-embed-amd64.zip 放在 data 下。用 .venv 中的 Python 运行 tools/build_portable.py --prepare，脚本检查嵌入式解释器的 SHA-256 和依赖的 RECORD 文件。tools/build_portable.py 使用发布快照校验模型及程序，按白名单打包，可加 --output 指向新的 ZIP。tools/check_portable.py --zip 指向该 ZIP 会解压到带有中文和空格的测试路径，校验文件哈希，在缩减后的系统路径中运行启动器和回归测试，不开启麦克风。
