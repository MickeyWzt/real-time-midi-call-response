"""Shared paths and report writer for the piano experiments."""
import json
from pathlib import Path

MODEL = Path(__file__).resolve().parent / "original"


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
