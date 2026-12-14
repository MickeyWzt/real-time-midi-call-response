# 旧版识别器对照

这三个文件是生成 [真人演奏对照](../../reports/comparison_test.json) 和 [快速扫弦对照](../../reports/comparison_fast.json) 时使用的 PerformanceTracker 及其两个依赖。源文件的 SHA-256 记录在报告的 bridge_sha256 字段中。

它们来自先前的多音吉他桥开发版本，区别于项目主目录的单音 MIDI 桥。只有训练目录中的 compare_bridge 会加载它们。工作室实时接句、文件接句和独立包都不依赖这些文件。
