"""Only the research tools require the archived corpora. No writes outside V3."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(os.environ.get("FY_ARCHIVE", ROOT.parent))
V2 = ARCHIVE / "guitar-studio-v2"
GS = ARCHIVE / "guitar-studio" / "data" / "raw"
DUETS = V2 / "lab" / "raw" / "12802440" / "GuitarDuets.zip"
WORK, ASSETS, LISTEN, MODELS, REPORTS = (ROOT / d for d in ("work", "assets", "listen", "models", "reports"))
if (ROOT/'fy'/'train.py').exists():
    for _folder in WORK, ASSETS, LISTEN, MODELS, REPORTS:
        _folder.mkdir(exist_ok=True)
