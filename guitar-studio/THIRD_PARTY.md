# 运行组件和资料

源代码版本可以使用自己的 Python 环境。Windows x64 独立包附带以下组件，位于 guitar-studio/runtime。各组件保留其发行包的版权和许可文件。独立包的 python312._pth 指向包内模块和项目，不会搜索系统的 Python 扩展。模型是本项目训练并导出为数值数组的权重。训练用 PyTorch、数据缓存、钢琴模型和用户录音不在独立包内。

| 组件 | 打包版本 | 许可或上游说明 |
|---|---|---|
| [CPython](https://www.python.org/downloads/release/python-31210/) | 3.12.10 x64 embeddable | runtime/LICENSE.txt |
| [NumPy](https://numpy.org/) | 2.5.5 | numpy-2.5.5.dist-info/licenses |
| [SciPy](https://scipy.org/) | 1.18.1 | scipy-1.18.1.dist-info/LICENSE.txt |
| [SoundFile](https://github.com/bastibe/python-soundfile) | 0.14.0 | soundfile-0.14.0.dist-info/LICENSE 与 licensing/license_notes.md |
| [sounddevice](https://github.com/spatialaudio/python-sounddevice) | 0.5.6 | sounddevice-0.5.6.dist-info/licenses |
| [cffi](https://cffi.readthedocs.io/) | 2.1.1 | cffi-2.1.1.dist-info/licenses |
| [pycparser](https://github.com/eliben/pycparser) | 3.12 | pycparser-3.12.dist-info/licenses |
| [typing_extensions](https://github.com/python/typing_extensions) | 4.16.0 | typing_extensions-4.16.0.dist-info/licenses |

表中 Python 扩展的相对路径从 runtime/Lib/site-packages 起算。[libsndfile](https://github.com/libsndfile/libsndfile) 及音频格式依赖由 SoundFile 提供，相关源码与版权说明在 licensing/license_notes.md 内。[PortAudio](https://www.portaudio.com/) 由 sounddevice 的 Windows 包提供。NumPy 与 SciPy 自带数值计算库及其相关许可。

[随附录音及变更](examples/SOURCES.md) · [训练与检验资料](reports/验证.md) · [Klangio 上游许可](examples/Klangio-LICENSE.txt)
