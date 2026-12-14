"""Prepare the released AMT graph and static checkpoint chunks for the browser."""

import argparse
import os
from contextlib import ExitStack

from scripts.local_piano import candidates, find_model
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
PACK = "amt-piano-v9.zip"
PACK_SHA256 = "16ee0c824bf1393f7bedd6cb9e27f85ac0ec33afbf73f22a878c437ba6e6721c"
FILES = {
    "browser/amt-variants.onnx": "a3fa7db5bf57596743a8cf6433de48e5b8e1453f995e58eaa7e28c617ae519ad",
    "jazz/adapter_config.json": "0d4cd65bd4d6f075d5e9e2aff669c6005056400d6aa6bcd156bcc753a01790de",
    "jazz/adapter_model.safetensors": "85eebe6d4b51743c6c9338feeefdee6668712c5af8df93b89531fef5a8817f6f",
    "crd/adapter_config.json": "0d4cd65bd4d6f075d5e9e2aff669c6005056400d6aa6bcd156bcc753a01790de",
    "crd/adapter_model.safetensors": "56e41471690fbdec937197ffe246fc87ddfe5e83ee743ad5187c7b9e38579a1e",
    "long/adapter_config.json": "0d4cd65bd4d6f075d5e9e2aff669c6005056400d6aa6bcd156bcc753a01790de",
    "long/adapter_model.safetensors": "cc9adcd398ee6a6b2f0d85b82c16bb7c8dd76029adcc258eed7fea14decc8ec5"
}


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
    def dest(member):
        if member == "browser/amt-variants.onnx":
            return ROOT / "src/model/amt-variants.onnx"
        return ROOT / "adapters" / member

    if not all(matches(dest(name), digest) for name, digest in FILES.items()):
        archive = archive_path(args.graph_zip, temporary, "amt-models-v3", PACK, PACK_SHA256)
        with zipfile.ZipFile(archive) as zipped:
            for name, digest in FILES.items():
                write_verified(dest(name), zipped.read(name), digest)

    manifest = json.loads((ROOT / "src/model/manifest.json").read_text(encoding="utf-8"))
    project = ROOT.parents[2] if ROOT.name == "browser" else ROOT
    local = None if args.original_zip else find_model(candidates(project, Path.home(), os.environ))
    if args.local:
        if not local:
            sys.exit("No matching base. Extract amt-original.zip here and run again.")
        print("Ready: verified local base and adapter pack. Build and run scripts/local_piano.py.")
        return

    chunks = ROOT / "public/api/model/chunks"
    if not all(matches(chunks / str(i), digest) for i, digest in enumerate(manifest["chunks"])):
        with ExitStack() as stack:
            if local:
                checkpoint = stack.enter_context(local.open("rb"))
            else:
                archive = archive_path(args.original_zip, temporary, "amt-models-v1", "amt-original.zip",
                                       "c59e8fe235b1663efee506b01c0e3710d65b402adae131d7c3782bb32406b969")
                zipped = stack.enter_context(zipfile.ZipFile(archive))
                checkpoint = stack.enter_context(zipped.open("original/pytorch_model.bin"))
            for index, digest in enumerate(manifest["chunks"]):
                write_verified(chunks / str(index), checkpoint.read(manifest["chunkSize"]), digest)
            if checkpoint.read(1):
                raise ValueError("Checkpoint exceeds the published manifest size")
    print(f"Ready: three-model graph and {len(manifest['chunks'])} verified checkpoint chunks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-zip", type=Path, help="Use the matching amt-piano-v9.zip archive")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local", action="store_true", help="Reuse a local checkpoint without copying chunks")
    group.add_argument("--original-zip", type=Path, help="Use an existing amt-models-v1 original checkpoint ZIP")
    options = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory() as staging:
            prepare(options, Path(staging))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(str(exc))
