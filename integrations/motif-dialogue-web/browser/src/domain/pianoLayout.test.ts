import { describe, expect, it } from "vitest";
import { fitRange, isBlackKey, keyCenter, octaveRange } from "./pianoLayout";

describe("positions shared by the piano keys and their notes", () => {
  it("centers natural notes on key faces and accidentals on the matching seams", () => {
    const start = keyCenter(60) - .5;
    expect([60, 61, 62, 64, 65, 66, 84].map(midi => keyCenter(midi) - start)).toEqual([.5, 1, 1.5, 2.5, 3.5, 4, 14.5]);
    expect([60, 61, 62, 64, 65, 66, 84].map(isBlackKey)).toEqual([false, true, false, false, false, true, false]);
  });

  it("keeps a visible chord still and fits distant MIDI notes without folding their pitches", () => {
    const middle = octaveRange(5, 2);
    expect(middle).toEqual({ first: 60, last: 84 });
    expect(fitRange(middle, 2, [60, 72, 84])).toBe(middle);
    expect(fitRange(middle, 2, [36, 81, 96])).toEqual({ first: 36, last: 96 });
    expect(fitRange(middle, 1, [127])).toEqual({ first: 120, last: 127 });
    expect(fitRange(middle, 1, [0])).toEqual({ first: 0, last: 12 });
  });
});
