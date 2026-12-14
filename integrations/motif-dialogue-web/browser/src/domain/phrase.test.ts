import { describe, expect, it } from "vitest";
import { SilenceBoundary, analyzePhrase, localPause } from "./phrase";
import type { CapturedNote } from "./types";

const note = (midi: number, start: number, end = start + 0.2): CapturedNote => ({
  midi,
  velocity: 90,
  start,
  end,
});

it("waits through rests in repeated-key figures and accounts for held chord releases", () => {
  const repeated=[0,.24,.64,.8,1.28,1.44].map(t=>note(62,t,t+.1));
  expect(localPause(repeated,.9)).toBeGreaterThan(.54);
  const chord=[48,55,67].map(m=>note(m,15,15.65));
  expect(localPause(chord,1.4)).toBeCloseTo(.49,4);
  expect(localPause(chord.map(n=>({...n,start:n.start+500,end:n.end+500})),1.4)).toBeCloseTo(.49,4);
});

describe("SilenceBoundary", () => {
  it("uses a shorter bounded cutoff for dense playing", () => {
    const boundary = new SilenceBoundary();
    [0, 0.12, 0.24, 0.36, 0.48].forEach((at) => boundary.observeOnset(at));
    expect(boundary.cutoffSeconds).toBeCloseTo(0.45, 2);
    expect(boundary.shouldCommit(0.92)).toBe(false);
    expect(boundary.shouldCommit(0.94)).toBe(true);
  });

  it("allows a longer pause for sparse playing", () => {
    const boundary = new SilenceBoundary();
    [0, 1.1, 2.2].forEach((at) => boundary.observeOnset(at));
    expect(boundary.cutoffSeconds).toBeGreaterThan(0.9);
    expect(boundary.cutoffSeconds).toBeLessThanOrEqual(1.4);
  });

  it("does not commit an empty phrase", () => {
    expect(new SilenceBoundary().shouldCommit(5)).toBe(false);
  });

  it("clusters chord onsets and confirms a revocable candidate after 150 ms", () => {
    const boundary = new SilenceBoundary({
      theta: 0.05,
      minIntensity: 0.25,
      chordClusterWindow: 0.08,
      confirmationDelay: 0.15,
      minCutoff: 0.45,
      maxCutoff: 1.4,
    });
    boundary.observeOnset(0);
    boundary.observeOnset(0.04);
    boundary.observeOnset(0.2);

    expect(boundary.onsetClusterCount).toBe(2);
    expect(boundary.tick(0.81)?.type).toBe("candidate");
    expect(boundary.tick(0.94)).toBeNull();
    expect(boundary.tick(0.97)).toMatchObject({
      type: "commit",
      confirmationDelay: 0.16,
      onsetClusterCount: 2,
    });
  });

  it("revokes a candidate when a new note arrives", () => {
    const boundary = new SilenceBoundary({
      theta: 0.05,
      minIntensity: 0.25,
      confirmationDelay: 0.15,
      minCutoff: 0.45,
      maxCutoff: 0.45,
    });
    boundary.observeOnset(0);
    boundary.observeOnset(0.2);
    expect(boundary.tick(0.66)?.type).toBe("candidate");
    expect(boundary.observeOnset(0.7)).toMatchObject({
      type: "cancel",
      reason: "new_note_on",
    });
    expect(boundary.candidateTime).toBeNull();
  });
});

describe("analyzePhrase", () => {
  it("extracts intervals, rhythm, range, density and contour", () => {
    const profile = analyzePhrase([
      note(60, 0),
      note(64, 0.5),
      note(67, 1),
      note(65, 2),
    ]);
    expect(profile.intervals).toEqual([4, 3, -2]);
    expect(profile.rhythmRatios).toEqual([1, 1, 2]);
    expect(profile.pitchRange).toEqual([60, 67]);
    expect(profile.contour).toBe("arched");
    expect(profile.noteCount).toBe(4);
  });

  it("rejects empty input", () => {
    expect(() => analyzePhrase([])).toThrow("Phrase requires at least one note");
  });
});
