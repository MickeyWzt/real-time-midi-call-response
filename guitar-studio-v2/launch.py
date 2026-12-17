"""Local bootstrap for the Mac build. No user site, no downloads."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
runtime = Path(sys.argv.pop(1)).resolve()
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(runtime / "vendor")]
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"


def start():
    if sys.argv[1:] == ["--probe"]:
        import sounddevice as sd
        import numpy, scipy.signal, soundfile
        print("Core Audio / PortAudio", sd.get_portaudio_version()[1])
        print("libsndfile", soundfile.__libsndfile_version__)
        return
    if sys.argv[1:] == ["--check"]:
        from check_install import check
        check()
        return
    from studio.__main__ import main
    sys.argv.insert(1,"web")
    main()


if __name__ == "__main__":
    start()
