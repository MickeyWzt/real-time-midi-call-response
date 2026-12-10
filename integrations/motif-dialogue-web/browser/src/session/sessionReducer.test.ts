import { describe, expect, it } from "vitest";
import { initialSessionState, sessionReducer } from "./sessionReducer";

describe("dialogue session reducer", () => {
  it("arms and starts listening on the first note", () => {
    const armed = sessionReducer(initialSessionState, { type: "ARM" });
    expect(armed.phase).toBe("idle");
    expect(armed.armed).toBe(true);
    expect(sessionReducer(armed, { type: "FIRST_NOTE" }).phase).toBe("listening");
  });

  it("moves through understanding and responding", () => {
    const listening = { ...initialSessionState, armed: true, phase: "listening" as const };
    const understanding = sessionReducer(listening, { type: "BOUNDARY", intent: "vary" });
    expect(understanding).toMatchObject({ phase: "understanding", activeIntent: "vary" });
    const responding = sessionReducer(understanding, { type: "RESPONSE_READY" });
    expect(responding.phase).toBe("responding");
  });

  it("completes or skips back to listening and remembers the intent", () => {
    const responding = { ...initialSessionState, armed: true, phase: "responding" as const, activeIntent: "complete" as const };
    const complete = sessionReducer(responding, { type: "RESPONSE_FINISHED" });
    expect(complete.phase).toBe("listening");
    expect(complete.intentHistory).toEqual(["complete"]);
    expect(complete.round).toBe(1);
    expect(sessionReducer(responding, { type: "SKIP" }).phase).toBe("listening");
  });

  it("stops and panics safely", () => {
    const running = { ...initialSessionState, armed: true, phase: "responding" as const };
    expect(sessionReducer(running, { type: "PANIC" })).toMatchObject({ phase: "idle", armed: true });
    expect(sessionReducer(running, { type: "STOP" })).toEqual(initialSessionState);
  });

  it("returns to listening when the paper model is unavailable", () => {
    const understanding = { ...initialSessionState, armed: true, phase: "understanding" as const, activeIntent: "vary" as const };
    expect(sessionReducer(understanding, { type: "GENERATION_FAILED" })).toMatchObject({
      phase: "listening",
      activeIntent: null,
      round: 1,
    });
  });
});
