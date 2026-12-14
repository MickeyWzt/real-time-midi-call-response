import type { CapturedNote } from "./types";
import pauseLayers from "./pianoPause.json";

export type PhraseContour = "flat" | "rising" | "falling" | "arched" | "valley" | "mixed";
export type ClosureTendency = "closed" | "open" | "neutral";

export interface PhraseProfile {
  duration: number;
  noteCount: number;
  pitchRange: [number, number];
  density: number;
  intervals: number[];
  rhythmRatios: number[];
  contour: PhraseContour;
  repeatedTail: boolean;
  closure: ClosureTendency;
}

export interface SilenceBoundaryOptions {
  theta?: number;
  windowSize?: number;
  minIntensity?: number;
  minCutoff?: number | null;
  maxCutoff?: number | null;
  chordClusterWindow?: number;
  confirmationDelay?: number;
}

export type BoundaryTransition =
  | { type: "candidate"; candidateTime: number; cutoff: number; onsetClusterCount: number }
  | { type: "cancel"; candidateTime: number; cancelTime: number; reason: "new_note_on"; onsetClusterCount: number }
  | { type: "commit"; candidateTime: number; commitTime: number; confirmationDelay: number; cutoff: number; onsetClusterCount: number };

const round = (value: number, places = 3) => Number(value.toFixed(places));

export class SilenceBoundary {
  private readonly onsets: number[] = [];
  private lastOnset: number | null = null;
  private clusterStart: number | null = null;
  private _candidateTime: number | null = null;
  private readonly theta: number;
  private readonly windowSize: number;
  private readonly minIntensity: number;
  private readonly minCutoff: number | null;
  private readonly maxCutoff: number | null;
  private readonly chordClusterWindow: number;
  private readonly confirmationDelay: number;

  constructor(options: SilenceBoundaryOptions = {}) {
    this.theta = options.theta ?? 0.05;
    this.windowSize = options.windowSize ?? 8;
    this.minIntensity = options.minIntensity ?? 0.25;
    this.minCutoff = options.minCutoff === undefined ? 0.45 : options.minCutoff;
    this.maxCutoff = options.maxCutoff === undefined ? 1.4 : options.maxCutoff;
    this.chordClusterWindow = options.chordClusterWindow ?? 0.08;
    this.confirmationDelay = options.confirmationDelay ?? 0.15;
  }

  observeOnset(at: number) {
    if (!Number.isFinite(at)) return null;
    const cancelled = this._candidateTime;
    this._candidateTime = null;
    if (this.clusterStart === null || at - this.clusterStart > this.chordClusterWindow) {
      this.onsets.push(at);
      if (this.onsets.length > this.windowSize) this.onsets.shift();
      this.clusterStart = at;
    }
    this.lastOnset = at;
    if (cancelled === null) return null;
    return {
      type: "cancel",
      candidateTime: cancelled,
      cancelTime: at,
      reason: "new_note_on",
      onsetClusterCount: this.onsets.length,
    } satisfies BoundaryTransition;
  }

  get cutoffSeconds() {
    const span = this.onsets.length < 2 ? 0 : this.onsets.at(-1)! - this.onsets[0];
    const density = span > 0 ? (this.onsets.length - 1) / span : this.minIntensity;
    const rate = Math.max(density, this.minIntensity);
    let cutoff = Math.log(1 / this.theta) / rate;
    if (this.minCutoff !== null) cutoff = Math.max(this.minCutoff, cutoff);
    if (this.maxCutoff !== null) cutoff = Math.min(this.maxCutoff, cutoff);
    return cutoff;
  }

  get candidateTime() { return this._candidateTime; }
  get onsetClusterCount() { return this.onsets.length; }

  tick(now: number): BoundaryTransition | null {
    if (this.lastOnset === null || this.onsets.length === 0) return null;
    const cutoff = this.cutoffSeconds;
    if (now - this.lastOnset <= cutoff) {
      this._candidateTime = null;
      return null;
    }
    if (this._candidateTime === null) {
      this._candidateTime = now;
      if (this.confirmationDelay > 0) {
        return { type: "candidate", candidateTime: now, cutoff, onsetClusterCount: this.onsets.length };
      }
    } else if (now - this._candidateTime < this.confirmationDelay) {
      return null;
    }
    const candidateTime = this._candidateTime ?? now;
    const confirmationDelay = round(now - candidateTime, 4);
    const transition: BoundaryTransition = {
      type: "commit",
      candidateTime,
      commitTime: now,
      confirmationDelay,
      cutoff,
      onsetClusterCount: this.onsets.length,
    };
    this.reset();
    return transition;
  }

  shouldCommit(now: number) {
    return this.lastOnset !== null && now - this.lastOnset >= this.cutoffSeconds;
  }

  reset() {
    this.onsets.length = 0;
    this.lastOnset = null;
    this.clusterStart = null;
    this._candidateTime = null;
  }
}

function contourFrom(intervals: number[]): PhraseContour {
  const signs = intervals.map(Math.sign).filter(Boolean);
  if (signs.length === 0) return "flat";
  if (signs.every((sign) => sign > 0)) return "rising";
  if (signs.every((sign) => sign < 0)) return "falling";

  const firstUp = signs[0] > 0;
  const lastUp = signs.at(-1)! > 0;
  if (firstUp && !lastUp) return "arched";
  if (!firstUp && lastUp) return "valley";
  return "mixed";
}

// Trained on gaps within and at the ends of piano passages (piano_pauses.py).
// Only key releases count as silence. No sustain tail or guessed key-up times.
export function localPause(notes: CapturedNote[], cutoff: number) {
  if (!notes.length) return cutoff;
  const sorted = [...notes].sort((a,b) => a.start - b.start);
  const first = sorted[0].start;
  const onsets: number[] = [], rests: number[] = [];
  const pitches = new Set<number>();
  let end = first, maxRest = 0;
  for (const note of sorted) {
    if (onsets.length === 0 || note.start-onsets.at(-1)! > .080001) onsets.push(note.start);
    if (note.start - end > .005) {
      rests.push(note.start-end);
      maxRest = Math.max(maxRest, note.start - end);
    }
    pitches.add(note.midi);
    end = Math.max(end,note.end);
  }
  const hold = end - sorted.at(-1)!.start;
  const intervals = onsets.slice(1).map((t,i) => t-onsets[i]).slice(-7);
  const average = (xs: number[]) => xs.reduce((a,b) => a+b,0)/Math.max(1,xs.length);
  const mean = average(intervals);
  const spread = Math.sqrt(average(intervals.map(v => (v-mean)**2)));
  const cap = (x: number) => Math.min(2,x);
  let x = [cutoff,Math.min(1.5,hold),cap(maxRest/.6),Math.min(1.5,onsets.length/10),
    Math.min(1.5,notes.length/24),cap((end-first)/3),cap(pitches.size/10),cap((Math.max(...pitches)-Math.min(...pitches))/22),
    cap((intervals.at(-1) ?? .6)/.6),cap(intervals.length ? Math.max(...intervals)/.6 : 1),cap((rests.at(-1) ?? 0)/.6),
    cap(average(sorted.slice(-6).map(n => n.end-n.start))/.4),cap(rests.length/6),cap(spread/.35)];
  for (const [i,layer] of pauseLayers.entries()) {
    x = layer.weight.map((row,j) => {
      const y = row.reduce((s,w,k) => s+w*x[k],layer.bias[j]);
      return i === pauseLayers.length-1 ? y : y/(1+Math.exp(-y));
    });
  }
  // Bound out-of-distribution predictions on single-key and isolated chord
  // prompts. For an established continuous phrase avoid a long trailing pause.
  let limit = notes.length >= 10 && maxRest < .312 ? .60 : 1.30;
  if (onsets.length === 1 && hold > .38 && pitches.size >= 3) limit = .49;
  if (pitches.size === 1) limit = Math.max(.58,maxRest+.12);
  return Math.max(.26,Math.min(limit,1.3,x[0]-.06));
}

export function analyzePhrase(input: CapturedNote[]): PhraseProfile {
  if (input.length === 0) throw new Error("Phrase requires at least one note");
  const notes = [...input].sort((a, b) => a.start - b.start || a.midi - b.midi);
  const firstStart = notes[0].start;
  const duration = Math.max(0.1, Math.max(...notes.map((note) => note.end)) - firstStart);
  const pitches = notes.map((note) => note.midi);
  const intervals = pitches.slice(1).map((pitch, index) => pitch - pitches[index]);
  const onsets = notes.map((note) => note.start);
  const iois = onsets.slice(1).map((onset, index) => onset - onsets[index]);
  const smallestIoi = Math.min(...iois.filter((ioi) => ioi > 0), 1);
  const rhythmRatios = iois.map((ioi) => round(ioi / Math.max(smallestIoi, 0.01), 2));
  const tail = pitches.slice(-3).map((pitch) => pitch % 12);
  const lastInterval = intervals.at(-1) ?? 0;
  const lastPitchClass = pitches.at(-1)! % 12;
  const closure: ClosureTendency =
    [0, 7].includes(lastPitchClass) || Math.abs(lastInterval) <= 1
      ? "closed"
      : Math.abs(lastInterval) >= 2
        ? "open"
        : "neutral";

  return {
    duration: round(duration),
    noteCount: notes.length,
    pitchRange: [Math.min(...pitches), Math.max(...pitches)],
    density: round(notes.length / duration),
    intervals,
    rhythmRatios,
    contour: contourFrom(intervals),
    repeatedTail: tail.length === 3 && new Set(tail).size === 1,
    closure,
  };
}
