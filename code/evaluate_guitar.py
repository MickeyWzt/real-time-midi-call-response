"""Evaluate Guitar-TECHS isolated notes and scales, one player at a time."""

import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import mido
import numpy as np

from guitar_midi import wave_blocks
from guitar_tracker import GuitarTracker


@dataclass(frozen=True, order=True)
class Note:
    start: float
    end: float
    pitch: int


def references(path):
    if path.suffix == ".jams":
        data = json.loads(path.read_text(encoding="utf-8"))
        return sorted(Note(v["time"], v["time"] + v["duration"], round(v["value"]))
                      for a in data["annotations"] if a["namespace"] == "note_midi"
                      for v in a["data"])
    notes, opened = [], defaultdict(deque)
    at = 0.0
    for msg in mido.MidiFile(path):
        at += msg.time  # Mido merges tracks and applies tempo changes here.
        if msg.type not in ("note_on", "note_off"):
            continue
        key = msg.channel, msg.note
        if msg.type == "note_on" and msg.velocity:
            opened[key].append(at)
        elif opened[key]:
            notes.append(Note(opened[key].popleft(), at, msg.note))
    return sorted(notes)


def recordings(root, player):
    # Official extracted archives, or the 22.05 kHz WAV/per-string JAMS mirror.
    pairs = []
    expected = {"singlenotes_allsinglenotes"} | {
        f"scales_{key}" for key in ("A", "Ab", "B", "Bb", "C", "D", "Db", "E", "Eb", "F", "G", "Gb")}
    seen = set()
    for wav in sorted(root.rglob("*.wav")):
        if "__MACOSX" in wav.parts or wav.name.startswith("._"):
            continue
        label = wav.stem
        if label.startswith(f"{player}_"):
            ref = wav.with_suffix(".jams")
        elif wav.parent.name == "directinput" and label.startswith("directinput_"):
            base = wav.parents[2]
            label = f"{base.name}_{wav.stem[len('directinput_'):]}"
            ref = base / "midi" / ("midi_" + wav.stem[len("directinput_"):] + ".mid")
        else:
            continue
        category = next((k for k in ("singlenotes", "scales")
                         if label == f"{player}_{k}" or label.startswith(f"{player}_{k}_")), None)
        if category:
            clip = label[len(player) + 1:]
            if clip in seen:
                raise ValueError(f"Duplicate recording {label}. Select one copy of the corpus.")
            if not ref.is_file():
                raise ValueError(f"Missing annotation for {wav}: {ref}")
            pairs.append((wav, ref))
            seen.add(clip)
    if seen != expected:
        raise ValueError(f"Expected the complete {player} split. Missing {sorted(expected - seen)}, "
                         f"unexpected {sorted(seen - expected)}.")
    return pairs


def track(wav):
    import soundfile as sf

    with sf.SoundFile(wav) as source:
        if source.channels != 1:
            raise ValueError(f"Expected mono DI: {wav}")
        tracker = GuitarTracker(source.samplerate)
        events = []
        for block in wave_blocks(source, 8192, 1):
            events.extend(tracker.feed(block))
        events.extend(tracker.reset())
        result, opened = [], None
        for event in events:
            if event.kind == "note_on":
                if opened is not None:
                    raise AssertionError("Overlapping output notes")
                opened = event
            else:
                if opened is None or opened.note != event.note:
                    raise AssertionError("Unpaired note-off")
                result.append(Note(opened.sample / tracker.rate, event.sample / tracker.rate, event.note))
                opened = None
        if opened:
            raise AssertionError("Stuck note")
        return result


def match(ref, pred, tolerance):
    """One-to-one chronological matching per pitch, maximizing the count within tolerance."""
    by_pitch = defaultdict(deque)
    for j, note in enumerate(pred):
        by_pitch[note.pitch].append(j)
    pairs = []
    for i, note in enumerate(ref):
        pool = by_pitch[note.pitch]
        while pool and pred[pool[0]].start < note.start - tolerance:
            pool.popleft()
        if pool and pred[pool[0]].start <= note.start + tolerance:
            pairs.append((i, pool.popleft()))
    return pairs


def score(ref, pred):
    pairs = match(ref, pred, 0.050)
    broad = match(ref, pred, 0.250)
    matched_ref, matched_pred = {i for i, _ in pairs}, {j for _, j in pairs}
    remaining = {j for j in range(len(pred)) if j not in matched_pred}
    octave = 0
    for i, n in enumerate(ref):
        if i in matched_ref:
            continue
        errors = [j for j in remaining if abs(n.pitch - pred[j].pitch) == 12
                  and abs(n.start - pred[j].start) <= 0.050]
        if errors:
            remaining.remove(min(errors, key=lambda j: abs(n.start - pred[j].start)))
            octave += 1
    merged = sum(1 for i in range(1, len(ref)) if i not in matched_ref
                 and ref[i].pitch == ref[i - 1].pitch
                 and any(p.pitch == ref[i].pitch and p.start < ref[i].start < p.end for p in pred))
    return dict(reference=len(ref), predicted=len(pred), matched=len(pairs), octave_errors=octave,
                merged_repeats=merged, matched_250ms=len(broad),
                delays_ms=[1000 * (pred[j].start - ref[i].start) for i, j in broad],
                offset_errors_ms=[1000 * abs(pred[j].end - ref[i].end) for i, j in pairs])


def summarize(scores):
    counts = {k: sum(s[k] for s in scores) for k in
              ("reference", "predicted", "matched", "octave_errors", "merged_repeats", "matched_250ms")}
    delays = [v for s in scores for v in s["delays_ms"]]
    offsets = [v for s in scores for v in s["offset_errors_ms"]]
    def p95(values):
        return round(float(np.percentile(values, 95)), 2) if values else None
    tp = counts["matched"]
    return dict(**counts, false_positive=counts["predicted"] - tp, missed=counts["reference"] - tp,
                precision=round(tp / counts["predicted"], 5) if counts["predicted"] else None,
                recall=round(tp / counts["reference"], 5) if counts["reference"] else None,
                availability_ms_p95=p95(delays), note_off_abs_ms_p95=p95(offsets),
                note_off_within_50ms=sum(error <= 50 for error in offsets))


def score_isolated_files(root, manifest):
    """Compare the full emitted sequence with the single known pitch of each clean clip."""
    items = []
    for label in json.loads(manifest.read_text(encoding="utf-8"))["items"]:
        clip, pitch = label["clip"], label["expected"]
        notes = [event.pitch for event in track(root / clip)]
        items.append(dict(clip=clip, expected=pitch, emitted=notes))
    return dict(files=len(items),
                first_pitch_correct=sum(v["emitted"][:1] == [v["expected"]] for v in items),
                exactly_one_correct_event=sum(v["emitted"] == [v["expected"]] for v in items),
                expected_pitch_present=sum(v["expected"] in v["emitted"] for v in items),
                emitted_notes=sum(len(v["emitted"]) for v in items), items=items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--player", choices=("P1", "P2"))
    mode.add_argument("--isolated-manifest", type=Path, help="score isolated files listed by path and known pitch")
    parser.add_argument("--tracker-sha256", help="require the frozen development tracker before evaluation")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    source = Path(__file__).with_name("guitar_tracker.py").read_text(encoding="utf-8")
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if args.tracker_sha256 and digest != args.tracker_sha256:
        parser.error("Tracker differs from the frozen development version.")
    if args.isolated_manifest:
        report = dict(tracker_sha256=digest, **score_isolated_files(args.root, args.isolated_manifest))
        summary = {k: v for k, v in report.items() if k != "items"}
    else:
        scores, files = [], {}
        for wav, ref in recordings(args.root, args.player):
            s = score([n for n in references(ref) if 40 <= n.pitch <= 88], track(wav))
            scores.append(s)
            files[str(wav.relative_to(args.root))] = summarize([s])
        summary = summarize(scores)
        report = dict(player=args.player, tracker_sha256=digest, files=files, total=summary)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
