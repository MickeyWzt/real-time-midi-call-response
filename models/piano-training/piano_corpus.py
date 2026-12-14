"""Build disjoint expressive piano examples from CRD and MAESTRO v3 MIDI."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from symusic import Score

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "data_sources"
DATA = HERE / "data/expressive_piano_v1"
RUN = HERE / "runs/expressive_piano_v1"
SEED = 20261212
MAESTRO = SOURCE / "maestro-v3.0.0-midi.zip"
CRD = SOURCE / "CRD.zip"
CHECKSUMS = {
    MAESTRO: "70470ee253295c8d2c71e6d9d4a815189e35c89624b76d22fce5a019d5dde12c",
    CRD: "04d140162d1c7da805218aab6f540af128ef8221019786eca688fac2ad49b954",
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def as_notes(score, tracks=None):
    """Use physical key durations, in centiseconds. Preserve staggered piano attacks."""
    hits = {}
    for track in score.tracks:
        if tracks and track.name not in tracks:
            continue
        for note in track.notes:
            if not 21 <= note.pitch <= 108 or note.duration < .02:
                continue
            key = (round(note.time * 100), note.pitch)
            duration, velocity = hits.get(key, (0, 0))
            hits[key] = (max(duration, min(995, round(note.duration * 100))), max(velocity, note.velocity))
    if not hits:
        return []
    start = min(hits)[0]
    return [[t-start, hits[t, p][0], p, hits[t, p][1]] for t, p in sorted(hits)]


def normalize(notes):
    t0 = notes[0][0]
    return [[t-t0, d, p, v] for t, d, p, v in notes]


def span(notes):
    return max(n[0] + n[1] for n in notes)


def section(notes, start, end):
    cutoff = notes[end][0] if end < len(notes) else 10**10
    return normalize([(t, min(d, cutoff-t), p, v) for t, d, p, v in notes[start:end]])


def performance_segments(archive, metadata, rng):
    """Sample consecutive musical passages around gaps in the attack stream."""
    path = "maestro-v3.0.0/" + metadata["midi_filename"]
    notes = as_notes(Score.from_midi(archive.read(path), ttype="second"))
    if len(notes) < 60:
        return
    ticks = np.asarray([n[0] for n in notes])
    splits = np.flatnonzero(np.diff(ticks) >= 15) + 1
    if len(splits) < 3:
        return
    indices = list(range(1, len(splits)-1))
    rng.shuffle(indices)
    chosen = []
    for index in indices[:240]:
        midpoint = splits[index]
        middle = ticks[midpoint]
        if any(abs(middle - t) < 1300 for t in chosen):
            continue
        length = rng.randint(300, 610)
        i = np.searchsorted(ticks[splits], middle - length)
        k = np.searchsorted(ticks[splits], middle + length)
        if i >= index or k >= len(splits):
            continue
        left, right = splits[i], splits[k]
        if not (9 <= midpoint-left <= 78 and 9 <= right-midpoint <= 78):
            continue
        if not 200 <= middle - ticks[left] <= 680 or ticks[right]-middle > 740:
            continue
        call, reply = section(notes, left, midpoint), section(notes, midpoint, right)
        if len({n[2] for n in call}) < 4 or len({n[2] for n in reply}) < 4:
            continue
        chosen.append(middle)
        yield int(midpoint), call, reply
        if len(chosen) >= 8:
            break


def maestro_pairs():
    with zipfile.ZipFile(MAESTRO) as z:
        raw = z.read("maestro-v3.0.0/maestro-v3.0.0.csv").decode("utf-8-sig")
        for idx, meta in enumerate(csv.DictReader(io.StringIO(raw))):
            split = {"validation": "valid"}.get(meta["split"], meta["split"])
            for cut, call, reply in performance_segments(z, meta, random.Random(SEED + idx)):
                yield dict(id=f"m{idx}_{cut}", song=f"m{idx}", split=split, source="performance",
                           call=call, response=reply)


def crd_pairs():
    prior = json.loads((HERE / "splits.json").read_bytes())
    mapping = {x["song"]: x for x in prior}
    assert len(mapping) == 620
    with zipfile.ZipFile(CRD) as z:
        files = defaultdict(list)
        for path in sorted(z.namelist()):
            if path.endswith("_c.mid"):
                key = Path(path).name[:-6]
                files[key[:3]].append(key)
        for sid, row in mapping.items():
            keys = files[sid]
            rng = random.Random(SEED + int(sid))
            rng.shuffle(keys)
            keys.remove(row["id"])
            keys.insert(0, row["id"])
            seen = set()
            kept = 0
            for key in keys:
                scores = [Score.from_midi(z.read(f"CRD/{key}_{letter}.mid"), ttype="second")
                          for letter in ("c", "r")]
                a, b = (as_notes(s, {"MELODY", "PIANO", "BRIDGE"}) for s in scores)
                if not a or not b or len(a) + len(b) > 300:
                    continue
                fingerprint = tuple((t,p) for t, _, p, _ in a)
                if fingerprint in seen:
                    continue
                if kept and (min(len(a), len(b)) < 6 or max(len(a), len(b)) > 90 or
                             min(span(a),span(b)) < 140 or max(span(a),span(b)) > 1100):
                    continue
                seen.add(fingerprint)
                yield dict(id=key, song=sid, split=row["split"], source="crd", call=a, response=b)
                if not kept:
                    for part, source in [("MELODY", "line"), ("PIANO", "piano")]:
                        left, right = (as_notes(s, {part}) for s in scores)
                        if min(len(left), len(right)) >= 4:
                            yield dict(id=key, song=sid, split=row["split"], source=source,
                                       call=left, response=right)
                kept += 1
                if row["split"] != "train" or kept >= 6:
                    break


def read_corpus():
    meta = json.loads((DATA / "manifest.json").read_bytes())
    assert checksum(DATA / "pairs.jsonl") == meta["pairs_sha256"]
    with (DATA / "pairs.jsonl").open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    for path, digest in CHECKSUMS.items():
        if checksum(path) != digest:
            raise RuntimeError(f"Unexpected dataset: {path}")
    DATA.mkdir(parents=True, exist_ok=True)
    by_song = {}
    count = Counter()
    with (DATA / "pairs.partial").open("w", encoding="utf-8") as out:
        for generator in (crd_pairs, maestro_pairs):
            for row in generator():
                assert by_song.setdefault(row["song"], row["split"]) == row["split"]
                count[row["split"] + "/" + row["source"]] += 1
                out.write(json.dumps(row, separators=(",",":")) + "\n")
            print(dict(count), flush=True)
    (DATA / "pairs.partial").replace(DATA / "pairs.jsonl")
    manifest = dict(seed=SEED, counts=dict(count), pairs_sha256=checksum(DATA / "pairs.jsonl"),
                    source_sha256={p.name:d for p,d in CHECKSUMS.items()},
                    splits="Fixed CRD works from the previous pilot, official MAESTRO v3 splits",
                    performance="Adjacent piano passages from MAESTRO, not annotated conversational turns")
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
