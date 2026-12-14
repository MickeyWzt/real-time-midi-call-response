import { describe, expect, it, vi } from "vitest";
import type { CapturedNote, ScheduledNote } from "../domain/types";
import { generatePhrase } from "./phraseDecoder";
import { seededRandom } from "./variants";

function scores(...entries: [number, number][]) {
  const logits = new Float32Array(55_028).fill(-Infinity);
  for (const [token, logit] of entries) logits[token] = logit;
  return logits;
}

function phrase(midi: number, start: number, duration = 0.2, velocity = 80): CapturedNote {
  return { midi, start, end: start + duration, velocity };
}

const active = () => false;

describe("browser AMT phrase generation", () => {
  it.each([0, 1])("keeps both the first and following reply pitches on trained role %i", async role => {
    const history: number[][] = [];
    const predict = async (tokens: number[]) => {
      history.push(tokens);
      const slot = (tokens.length - 1) % 3;
      if (slot === 0) return scores([tokens.length === 4 ? 25 : tokens.length === 7 ? 50 : 850, 0]);
      if (slot === 1) return scores([10_016, 0]);
      return scores([11_064, 0], [11_128 + 65, 0], [11_000 + 129 * 128, 100]);
    };
    const notes: ScheduledNote[] = [];
    const engine = await generatePhrase([phrase(60, 0)], predict, n => notes.push(n), active, seededRandom(42), role);
    const pitch = role ? 65 : 64;
    expect(engine).toBe("controlled_amt");
    expect(notes.map(n => n.midi)).toEqual([pitch, pitch]);
    expect(history.at(-1)).toEqual([55_026, 0, 10_020, 11_060,
      role ? 32 : 25, 10_016, 11_000 + 128 * role + pitch, 50, 10_016, 11_000 + 128 * role + pitch]);
    expect(notes[0].start).toBe(role ? 0 : 0.25);
  });
  it("masks each slot, samples in arrival-time order and reports onset relative to the last prompt onset", async () => {
    const initial = [55_026, 0, 10_040, 11_060, 50, 10_025, 11_064];
    const instrumentPitch = 11_000 + 2 * 128 + 66;
    const output = [
      scores([2, 99], [10_019, 99], [55_026, 99], [65, 0], [66, -6]),
      scores([10_056, 0], [66, 99], [11_060, 99]),
      scores([instrumentPitch, 0], [65, 99], [10_056, 99]),
      scores([251, 0]),
    ];
    const predict = vi.fn(async (_tokens: number[]) => output.shift()!);
    const notes: ScheduledNote[] = [];
    const call = [phrase(64, 10.5, 0.25), phrase(60, 10, 0.4)];
    expect(await generatePhrase(call, predict, n => notes.push(n), active)).toBe("controlled_amt");
    expect(notes).toMatchObject([{ midi: 66, start: 0.15, duration: 0.56 }]);
    expect(predict.mock.calls.map(([tokens]) => tokens)).toEqual([
      initial, [...initial, 65], [...initial, 65, 10_056], [...initial, 65, 10_056, instrumentPitch],
    ]);
  });

  it("uses the second draw from the nucleus when its probability mass is selected", async () => {
    const random = vi.spyOn(Math, "random").mockReturnValue(0.9);
    try {
      const output = [scores([25, 0], [40, -0.5]), scores([10_020, 0]), scores([11_065, 0]), scores([800, 0])];
      const notes: ScheduledNote[] = [];
      await generatePhrase([phrase(64, 0)], async () => output.shift()!, n => notes.push(n), active);
      expect(notes.map(note => note.start)).toEqual([0.4]);
    } finally {
      random.mockRestore();
    }
  });

  it("retains repeated attacks, timing and velocity when generation ends before the first note", async () => {
    const call = [60, 67, 67, 67, 67, 67].map((midi, i) => phrase(midi, 10 + i * 0.2, 0.2, 75 + i));
    const predict = vi.fn(async (_tokens: number[]) => scores([8000, 0]));
    const notes: ScheduledNote[] = [];
    expect(await generatePhrase(call, predict, n => notes.push(n), active)).toBe("motif_fallback");
    expect(predict.mock.calls[0][0]).toEqual([55_026, 0, 10_020, 11_060,
      ...[20,40,60,80,100].flatMap(tick => [tick, 10_020, 11_067])]);
    expect(notes.map(n => n.midi)).toEqual([77, 70, 70, 70, 70, 70]);
    expect(notes.map(n => n.start)).toEqual([0, .33, .67, 1, 1.33, 1.67]);
    expect(notes.map(n => n.velocity)).toEqual([75, 76, 77, 78, 79, 80]);
  });

  it("conditions touch on the player even for identical sampled note tokens", async () => {
    const answer = async (velocity: number) => {
      const logits = [scores([10020,0]), scores([11193,0]), scores([900,0])];
      const notes: ScheduledNote[] = [];
      await generatePhrase([phrase(60,0,.6,velocity)], async () => logits.shift()!, n => notes.push(n),
        active, seededRandom(17), 1);
      return notes[0];
    };
    const soft = await answer(46);
    const loud = await answer(101);
    expect(soft.midi).toBe(loud.midi);
    expect(loud.velocity - soft.velocity).toBeGreaterThan(25);
  });

  it("bounds retrying a repeated pitch without transposing it or re-running identical predictions", async () => {
    const call = [phrase(60, 0), phrase(64, 0.25)];
    const predict = vi.fn(async (tokens: number[]) => {
      const part = (tokens.length - 1) % 3;
      const generated = Math.floor((tokens.length - 1) / 3) - call.length;
      const time = generated < 3 ? (generated + 2) * 25 : 800;
      return scores([[time, 10_020, 11_060][part], 0]);
    });
    const notes: ScheduledNote[] = [];
    expect(await generatePhrase(call, predict, n => notes.push(n), active)).toBe("controlled_amt");
    expect(notes.map(n => [n.midi, n.start])).toEqual([[60, 0.25], [60, 0.5], [60, 0.75]]);
    expect(predict).toHaveBeenCalledTimes(10);
  });

  it("bounds model context and rebases arrival times to the first retained event", async () => {
    const call = Array.from({ length: 340 }, (_, i) => phrase(63 + i % 5, i / 10, 0.15));
    const predict = vi.fn(async (_tokens: number[]) => scores([9999, 0]));
    await generatePhrase(call, predict, () => {}, active);
    const tokens = predict.mock.calls[0][0];
    expect(tokens).toHaveLength(1 + 339 * 3);
    expect(tokens.slice(0, 4)).toEqual([55_026, 0, 10_015, 11_064]);
    expect(tokens.at(-3)).toBe(3380);
  });

  it("ends when only a duplicate key at the same onset is predicted", async () => {
    const duration = scores([10_016, 0]);
    const pitch = scores([11_064, 0]);
    const predict = vi.fn(async (tokens: number[]) => {
      const part = (tokens.length - 1) % 3;
      if (part === 1) return duration;
      if (part === 2) return pitch;
      return scores([25, 0]);
    });
    const notes: ScheduledNote[] = [];
    expect(await generatePhrase([phrase(65, 0)], predict, n => notes.push(n), active)).toBe("controlled_amt");
    expect(notes.map(note => [note.start, note.midi])).toEqual([[0.25, 64]]);
    expect(predict.mock.calls.length).toBeLessThanOrEqual(7);
  });

  it("finishes a chord at the response length target and preserves its distinct pitches and durations", async () => {
    const notes: ScheduledNote[] = [];
    const response = [[25, 60, 18], [55, 61, 18], [110, 62, 18],
      [165, 60, 23], [165, 64, 31], [165, 67, 29]].flatMap(([tick, pitch, length]) => [
      scores([tick, 0]), scores([10_000 + length, 0]), scores([11_000 + pitch, 0]),
    ]).concat(scores([180, 0]));
    const call = [phrase(64, 0)];
    const predict = vi.fn(async () => response.shift()!);
    expect(await generatePhrase(call, predict, n => notes.push(n), active)).toBe("controlled_amt");
    expect(notes.map(n => n.start)).toEqual([0.25, 0.55, 1.1, 1.65, 1.65, 1.65]);
    expect(notes.slice(-3).map(n => [n.midi, n.duration])).toEqual([[60, 0.23], [64, 0.31], [67, 0.29]]);
    expect(predict).toHaveBeenCalledTimes(19);
  });

  it("releases a CRD melody at the next attack while leaving a held-bass call polyphonic", async () => {
    for (const bass of [false,true]) {
      const call = [phrase(60,0,bass ? .7 : .16),phrase(62,.23),phrase(64,.46)];
      const notes: ScheduledNote[] = [];
      const values = [scores([10080,0]),scores([11190,0]),scores([110,0]),scores([10026,0]),scores([11193,0]),scores([980,0])];
      await generatePhrase(call,async () => values.shift()!,n => notes.push(n),active,seededRandom(17),1);
      expect(notes).toHaveLength(2);
      expect(notes[0].duration).toBe(bass ? .8 : notes[1].start);
      expect(notes[1].duration).toBe(.26);
    }
  });

  it("propagates model failures, vocabulary mismatches and cancellations without playing a rescue", async () => {
    const call = [phrase(60, 0)];
    const emit = vi.fn();
    const error = new Error("weights unavailable");
    await expect(generatePhrase(call, () => Promise.reject(error), emit, active)).rejects.toBe(error);
    await expect(generatePhrase(call, async () => new Float32Array(12), emit, active)).rejects.toThrow("词表");
    let aborted = false;
    await expect(generatePhrase(call, async () => {
      aborted = true;
      return scores([25, 0]);
    }, emit, () => aborted)).rejects.toMatchObject({ name: "AbortError" });
    expect(emit).not.toHaveBeenCalled();
  });
});
