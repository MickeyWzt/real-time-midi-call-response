import sys
from pathlib import Path

runtime = Path(sys.argv.pop(1)).resolve()
sys.path[:0] = [str(runtime/'vendor'),str(Path(__file__).parent.resolve())]
if sys.argv[1:]==['--probe']:
    import sounddevice, soundfile, numpy, scipy.signal
    print('Audio libraries loaded')
else:
    from fy.portable import main
    main()
