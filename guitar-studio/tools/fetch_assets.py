"""Install the six Guitar Studio models and bundled audio, without replacing local edits."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "assets.json").read_bytes())


def verify(data, spec, name):
    if len(data) != spec["size"] or sha256(data).hexdigest() != spec["sha256"]:
        raise SystemExit(f"Size or SHA-256 mismatch for {name}")


def missing():
    todo = []
    for name, spec in MANIFEST["files"].items():
        path = ROOT / name
        if (not path.resolve().is_relative_to(ROOT) or path.is_symlink()
                or not ((name.startswith("models/") and name.endswith(".npz"))
                        or (name.startswith("examples/") and name.endswith(".wav")))):
            raise SystemExit(f"Invalid release path {name}")
        if path.exists():
            verify(path.read_bytes(), spec, name)
        else:
            todo.append(name)
    return todo


def install(file, todo):
    expected = MANIFEST["archive"]
    if file.seek(0, 2) != expected["size"]:
        raise SystemExit("Unexpected asset ZIP size")
    file.seek(0)
    verify(file.read(), expected, "asset ZIP")
    file.seek(0)
    with zipfile.ZipFile(file) as archive:
        for name in todo:
            data = archive.read(name)
            verify(data, MANIFEST["files"][name], name)
            path = ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as dst:
                dst.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file", type=Path, help="install from a downloaded asset ZIP")
    group.add_argument("--check", action="store_true", help="only validate the local files")
    args = parser.parse_args()
    todo = missing()
    if todo and args.check:
        raise SystemExit(f"{len(todo)} files missing. Run python tools/fetch_assets.py to install.")
    if todo and args.file:
        with args.file.open("rb") as file:
            install(file, todo)
    elif todo:
        src = MANIFEST["archive"]
        print(f"Downloading {src['url']} ({src['size']:,} bytes)", flush=True)
        try:
            with TemporaryFile() as file:
                request = Request(src["url"], headers={"User-Agent": "GuitarStudio/1"})
                with urlopen(request, timeout=90) as response:
                    while chunk := response.read(1024*1024):
                        if file.tell() + len(chunk) > src["size"]:
                            raise SystemExit("Unexpected extra data in asset ZIP")
                        file.write(chunk)
                install(file, todo)
        except OSError as exc:
            raise SystemExit(f"{exc}\nDownload {src['url']} and run this script with --file PATH.")
    if missing():
        raise SystemExit("Some assets could not be installed.")
    print(f"Verified {len(MANIFEST['files'])} model and audio files.")


if __name__ == "__main__":
    main()
