"""Prepare the released AMT graph and static checkpoint chunks for the browser."""

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RELEASES = "https://github.com/MickeyWzt/real-time-midi-call-response/releases/download"
GRAPH_SHA256 = "302f676972aaaf63bb61806389e80530a8ad64d82f5646c522ece10d55156c71"


def matches(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def archive_path(supplied_path, temporary, tag, filename, digest):
    path = supplied_path
    if path is None:
        path = temporary / filename
        url = f"{RELEASES}/{tag}/{filename}"
        print(f"Downloading {filename} from {tag} ...", flush=True)
        with urllib.request.urlopen(url, timeout=90) as response, path.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
    if not matches(path, digest):
        raise ValueError(f"Missing archive or incorrect SHA-256: {path}")
    return path


def write_verified(path, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Incorrect SHA-256 for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    pending = Path(output.name)
    try:
        with output:
            output.write(data)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def prepare(args, temporary):
    graph = ROOT / "src/model/amt-variants.onnx"
    if not matches(graph, GRAPH_SHA256):
        archive = archive_path(args.graph_zip, temporary, "amt-models-v2", "amt-browser-graph.zip",
                               "c0b4f7f0a17d54a219ffa7dcaaf06b0beed3a14efca8af5ca1ad6174028a0cca")
        with zipfile.ZipFile(archive) as zipped:
            write_verified(graph, zipped.read("browser/amt-variants.onnx"), GRAPH_SHA256)

    manifest = json.loads((ROOT / "src/model/manifest.json").read_text(encoding="utf-8"))
    chunks = ROOT / "public/api/model/chunks"
    if not all(matches(chunks / str(i), digest) for i, digest in enumerate(manifest["chunks"])):
        archive = archive_path(args.original_zip, temporary, "amt-models-v1", "amt-original.zip",
                               "c59e8fe235b1663efee506b01c0e3710d65b402adae131d7c3782bb32406b969")
        with zipfile.ZipFile(archive) as zipped, zipped.open("original/pytorch_model.bin") as checkpoint:
            for index, digest in enumerate(manifest["chunks"]):
                write_verified(chunks / str(index), checkpoint.read(manifest["chunkSize"]), digest)
            if checkpoint.read(1):
                raise ValueError("Checkpoint exceeds the published manifest size")
    print(f"Ready: three-model graph and {len(manifest['chunks'])} verified checkpoint chunks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-zip", type=Path, help="Use an existing amt-models-v2 browser graph ZIP")
    parser.add_argument("--original-zip", type=Path, help="Use an existing amt-models-v1 original checkpoint ZIP")
    options = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory() as staging:
            prepare(options, Path(staging))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
