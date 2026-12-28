"""Start the checked-in Live UI with the shared, loopback-only V9 launcher."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integrations/motif-dialogue-web/browser/scripts"))

import local_piano

if __name__ == "__main__":
    local_piano.CLIENT = ROOT / "docs/live-ui"
    raise SystemExit(local_piano.main(live=True))
