"""Parse annotations without depending on a particular JAMS Python release."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import zipfile
import numpy as np

from studio.strings import INTERVALS, SCALE, TUNING

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
CACHE = ROOT / 'data/frames'
MODELS = ROOT / 'models'
REPORTS = ROOT / 'reports'
EXAMPLES = ROOT / 'examples'
EGFX = ROOT.parent / 'tmp/guitar-validation'
TECH = ROOT.parent / 'tmp/guitar-strum'
OLD = ROOT.parent / 'deliverables/guitar-dialogue/input-tone'


@dataclass(frozen=True)
class Label:
    t: float
    notes: tuple[int, ...]       # pitch classes only if frets not given
    strings: tuple[int, ...] = ()
    length: float = .35
    direction: int = -1          # 0 = down, 1 = up, -1 = unlabelled
    root: int = -1
    quality: str = ""
    spread: float = -1.           # seconds from first to last onset, if measured

    @property
    def multi(self):
        return len(self.notes) >= 2

    @property
    def pc(self):
        return {n % 12 for n in self.notes}


def guitarset_split(name):
    # No recording by players 04 or 05 enters training.
    return {"04": "dev", "05": "test"}.get(name[:2], "train")


def strum_split(name):
    number = int(name.replace("recording_", "").split("_")[0])
    if number // 1000 == 4:
        return "test"
    if number % 1000 in {4, 9, 14, 19, 24, 27}:
        return "dev"
    return "train"


def strum_labels(path):
    result = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        stamp, direction, symbol = line.split()
        key, q = symbol.split('-')
        root = SCALE[key]
        quality = {"major":"", "minor":"m"}[q]
        notes = tuple((root+i) % 12 for i in INTERVALS[quality])
        result.append(Label(float(stamp), notes, direction={"U":1, "D":0}[direction],
                            root=root, quality=quality))
    return result


def gather(jams, spec="gs"):
    notes = []
    for ann in jams["annotations"]:
        if ann["namespace"] != "note_midi":
            continue
        s = int(ann["annotation_metadata"]["data_source"])
        for row in ann["data"]:
            p = int(round(row["value"]))
            if 39 <= p <= 89 and row["duration"] > (.12 if spec == "triad" else .033):
                notes.append((row["time"], s, p, row["duration"]))
    sequence = []
    group = []
    tol = {"gs": .056, "triad": .235, "scale": .06}[spec]
    for item in sorted(notes):
        if group and (item[0] - group[0][0] > tol or item[1] in {r[1] for r in group}):
            sequence.append(_label(group))
            group = []
        group.append(item)
    if group:
        sequence.append(_label(group))
    return sequence


def _label(group):
    row = sorted(group, key=lambda v: v[1])
    return Label(group[0][0], tuple(i[2] for i in row), tuple(i[1] for i in row),
                 float(np.median([i[3] for i in row])),spread=group[-1][0]-group[0][0])


def performances():
    with zipfile.ZipFile(RAW / "annotation.zip") as annotations:
        for name in sorted(p for p in annotations.namelist() if p.endswith(".jams")):
            doc = json.loads(annotations.read(name))
            bpm = next(a["data"][0]["value"] for a in doc["annotations"] if a["namespace"] == "tempo")
            yield Path(name).stem, float(bpm), gather(doc)


def summary():
    for src in ["gs", "strum"]:
        if src == "gs":
            tracks = [(guitarset_split(n), seq) for n,bpm,seq in performances()]
        else:
            tracks = [(strum_split(f.stem), strum_labels(f)) for f in sorted((RAW / 'strums').glob("*.strums"))]
        print(src, Counter(k for k,l in tracks))
        print(Counter(k for k,l in tracks for g in l), Counter(k for k,l in tracks for g in l if g.multi))


if __name__ == "__main__":
    summary()
