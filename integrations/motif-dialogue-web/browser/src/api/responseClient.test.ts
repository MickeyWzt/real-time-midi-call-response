import { describe, expect, it, vi } from "vitest";
import { requestEnhancedResponseStream } from "./responseClient";


describe("paper response stream", () => {
  it("delivers generated notes before the done event", async () => {
    const body = [
      { type: "meta", engine: "controlled_amt", engine_status: "ready", fallback_reason: null },
      { type: "note", note: { midi: 62, velocity: 90, start: 0, duration: 0.25 } },
      { type: "note", note: { midi: 65, velocity: 86, start: 0.4, duration: 0.3 } },
      { type: "done", control: { fallback_count: 0 } },
    ].map((item) => `${JSON.stringify(item)}\n`).join("");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body, { status: 200 })));
    const notes: number[] = [];

    const result = await requestEnhancedResponseStream(
      [
        { midi: 60, velocity: 90, start: 0, end: 0.2 },
        { midi: 64, velocity: 92, start: 0.5, end: 0.7 },
      ],
      "vary",
      new AbortController().signal,
      (note) => notes.push(note.midi),
    );

    expect(notes).toEqual([62, 65]);
    expect(result).toMatchObject({ engine: "controlled_amt", engineStatus: "ready", fallbackReason: null });
    vi.unstubAllGlobals();
  });
});
