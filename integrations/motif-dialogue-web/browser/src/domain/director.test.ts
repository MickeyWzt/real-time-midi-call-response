import { describe, expect, it } from "vitest";
import { chooseIntent } from "./director";
import type { PhraseProfile } from "./phrase";

const profile = (overrides: Partial<PhraseProfile> = {}): PhraseProfile => ({
  duration: 2,
  noteCount: 6,
  pitchRange: [60, 69],
  density: 3,
  intervals: [2, 2, 1, 2, 2],
  rhythmRatios: [1, 1, 1, 1, 1],
  contour: "rising",
  repeatedTail: false,
  closure: "open",
  ...overrides,
});

describe("Response Director", () => {
  it("honors a manually requested intent", () => {
    expect(chooseIntent(profile(), "question", [])).toBe("question");
  });

  it("imitates very short motifs", () => {
    expect(chooseIntent(profile({ noteCount: 3 }), "auto", [])).toBe("imitate");
  });

  it("varies a repeated tail", () => {
    expect(chooseIntent(profile({ repeatedTail: true }), "auto", [])).toBe("vary");
  });

  it("completes an open phrase unless that would repeat history", () => {
    expect(chooseIntent(profile(), "auto", [])).toBe("complete");
    expect(chooseIntent(profile(), "auto", ["complete"])).toBe("question");
  });
});
