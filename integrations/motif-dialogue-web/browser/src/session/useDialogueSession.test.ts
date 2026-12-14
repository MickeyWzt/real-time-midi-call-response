import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { PianoEngine } from "../audio/PianoEngine";
import * as responseClient from "../api/responseClient";
import { useDialogueSession } from "./useDialogueSession";
import { BrowserModel } from "../model/BrowserModel";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("interrupts the previous model and reuses the exact committed call, intent and seed", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ json: async () => ({ engine: "browser_amt" }) }));
  vi.spyOn(BrowserModel.prototype, "activate").mockResolvedValue(undefined);
  vi.spyOn(PianoEngine.prototype, "unlock").mockResolvedValue(undefined);
  vi.spyOn(PianoEngine.prototype, "noteOn").mockResolvedValue(undefined);
  const generate = vi.spyOn(BrowserModel.prototype, "generate").mockImplementation(async (_notes, _signal, emit) => {
    emit({ midi: 67, start: 0, duration: 2, velocity: 92 });
    return {engine:"controlled_amt", engineStatus:"ready", fallbackReason:null};
  });
  const { result } = renderHook(() => useDialogueSession("floating"));
  await act(async () => { await result.current.arm(); });
  act(() => { result.current.noteOn(60, 97, "keys"); result.current.noteOff(60, "keys"); });
  await act(async () => { await vi.advanceTimersByTimeAsync(150); });
  act(() => { result.current.noteOn(64, 90, "keys"); result.current.noteOff(64, "keys"); });
  await act(async () => { await vi.advanceTimersByTimeAsync(950); });
  expect(result.current.canReplay).toBe(true);
  expect(generate.mock.calls[0][3].variant).toBe("crd");
  for (const variant of ["original", "jazz", "crd"] as const) {
    const previous = generate.mock.calls.at(-1)!;
    act(() => result.current.selectVariant(variant));
    expect(previous[1].aborted).toBe(true);
    await act(async () => result.current.replay());
    const current = generate.mock.calls.at(-1)!;
    expect(current[0]).toEqual(generate.mock.calls[0][0]);
    expect(current[3]).toEqual({variant, seed:generate.mock.calls[0][3].seed});
  }
  expect(generate).toHaveBeenCalledTimes(4);
  act(() => result.current.stop());
  expect(result.current.canReplay).toBe(false);
});

it("creates one flight per attack, including a retrigger, and none on repeat, sustain or release", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ json: async () => ({ status: "unavailable" }) }));
  const sound = vi.spyOn(PianoEngine.prototype, "noteOn").mockResolvedValue(undefined);
  const { result } = renderHook(() => useDialogueSession("floating"));
  const pressed: number[] = [];
  const released: number[] = [];
  const clear = vi.fn();
  result.current.feedback.subscribe(event => {
    if (event.type === "press") pressed.push(event.midi);
    else if (event.type === "release") released.push(event.midi);
    else clear();
  });
  const key = (type: string, repeat = false) =>
    window.dispatchEvent(new KeyboardEvent(type, { key: "a", code: "KeyA", repeat }));

  await act(async () => { key("keydown"); key("keydown", true); });
  expect(pressed).toEqual([60]);
  await act(async () => { key("keyup"); result.current.setSustain(true); });
  expect(pressed).toEqual([60]);
  expect(released).toEqual([60]);
  await act(async () => { key("keydown"); result.current.noteOn(64, 90, "midi-test"); });
  expect(pressed).toEqual([60, 60, 64]);
  expect(sound).toHaveBeenCalledTimes(3);
  act(() => result.current.stop());
  expect(clear).toHaveBeenCalledOnce();
  expect([...result.current.feedback.heldPitches]).toEqual([]);
});

it("keeps a late batch of response notes spaced on the playback clock", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ json: async () => ({ status: "ready" }) }));
  vi.spyOn(PianoEngine.prototype, "unlock").mockResolvedValue(undefined);
  const sounded: number[] = [];
  vi.spyOn(PianoEngine.prototype, "noteOn").mockImplementation(async (_midi, _velocity, voice) => {
    if (typeof voice === "symbol") sounded.push(performance.now());
  });
  vi.spyOn(responseClient, "requestEnhancedResponseStream").mockImplementation(async (_notes, _intent, _signal, emit) => {
    await new Promise(resolve => setTimeout(resolve, 950));
    [0, 0.18, 0.38].forEach((start, i) => emit({ midi: 60 + i, start, velocity: 90, duration: 0.1 }));
    return { engine: "controlled_amt", engineStatus: "ready", fallbackReason: null };
  });
  const { result } = renderHook(() => useDialogueSession("floating"));
  await act(async () => { await result.current.arm(); });
  act(() => { result.current.noteOn(60, 80, "keys"); result.current.noteOff(60, "keys"); });
  await act(async () => { await vi.advanceTimersByTimeAsync(150); });
  act(() => { result.current.noteOn(64, 80, "keys"); result.current.noteOff(64, "keys"); });
  // Let the endpoint commit before delivering the delayed response.
  await act(async () => { await vi.advanceTimersByTimeAsync(720); });
  await act(async () => { await vi.advanceTimersByTimeAsync(2000); });
  expect(sounded).toHaveLength(3);
  expect(Math.abs(sounded[1] - sounded[0] - 180)).toBeLessThanOrEqual(1);
  expect(Math.abs(sounded[2] - sounded[1] - 200)).toBeLessThanOrEqual(1);
});

it("plays slowly decoded chord voices together and releases each at its own duration", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ json: async () => ({ engine: "browser_amt" }) }));
  vi.spyOn(BrowserModel.prototype, "activate").mockResolvedValue(undefined);
  vi.spyOn(PianoEngine.prototype, "unlock").mockResolvedValue(undefined);
  const attacks = new Map<symbol, { pitch: number; at: number }>();
  const lengths = new Map<number, number>();
  vi.spyOn(PianoEngine.prototype, "noteOn").mockImplementation(async (pitch, _velocity, key) => {
    if (typeof key === "symbol") attacks.set(key, { pitch, at: performance.now() });
  });
  vi.spyOn(PianoEngine.prototype, "noteOff").mockImplementation(key => {
    const attack = typeof key === "symbol" ? attacks.get(key) : undefined;
    if (attack) lengths.set(attack.pitch, performance.now() - attack.at);
  });
  vi.spyOn(BrowserModel.prototype, "generate").mockImplementation(async (_notes, _signal, emit) => {
    await new Promise(resolve => setTimeout(resolve, 1000));
    for (const [midi, duration] of [[60, 0.2], [64, 0.35], [67, 0.5]]) {
      emit({ midi, start: 0.1, duration, velocity: 92 });
      await new Promise(resolve => setTimeout(resolve, 140));
    }
    emit({ midi: 70, start: 0.12, duration: 0.1, velocity: 92 });
    await new Promise(resolve => setTimeout(resolve, 140));
    emit({ midi: 72, start: 0.3, duration: 0.15, velocity: 92 });
    return { engine: "controlled_amt", engineStatus: "ready", fallbackReason: null };
  });
  const { result } = renderHook(() => useDialogueSession("floating"));
  await act(async () => { await result.current.arm(); });
  act(() => {
    for (const pitch of [60, 64, 67]) result.current.noteOn(pitch, 80, "keys");
    for (const pitch of [60, 64, 67]) result.current.noteOff(pitch, "keys");
  });
  await act(async () => { await vi.advanceTimersByTimeAsync(4000); });
  const [first, second, third, rolled, last] = [...attacks.values()];
  expect([first.pitch, second.pitch, third.pitch, rolled.pitch, last.pitch]).toEqual([60, 64, 67, 70, 72]);
  expect([second.at, third.at]).toEqual([first.at, first.at]);
  expect(Math.abs(rolled.at - first.at - 20)).toBeLessThanOrEqual(1);
  expect(Math.abs(last.at - first.at - 200)).toBeLessThanOrEqual(1);
  expect([...lengths.entries()].sort((a, b) => a[0] - b[0])).toEqual([[60, 200], [64, 350], [67, 500], [70, 100], [72, 150]]);
});

it("cancels early local predictions when the player continues and never plays their notes", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({json:async () => ({engine:"browser_amt"})}));
  vi.spyOn(BrowserModel.prototype, "activate").mockResolvedValue(undefined);
  vi.spyOn(PianoEngine.prototype, "unlock").mockResolvedValue(undefined);
  const play = vi.spyOn(PianoEngine.prototype, "noteOn").mockResolvedValue(undefined);
  const generate = vi.spyOn(BrowserModel.prototype, "generate").mockImplementation(async (call, _signal, emit) => {
    emit({midi:call.length === 2 ? 70 : 71,start:0,duration:.16,velocity:76});
    return {engine:"controlled_amt", engineStatus:"ready",fallbackReason:null};
  });
  const {result} = renderHook(() => useDialogueSession("floating"));
  await act(async () => { await result.current.arm(); });
  act(() => {
    for (const p of [48,55]) { result.current.noteOn(p,75,"keys"); result.current.noteOff(p,"keys"); }
  });
  await act(async () => { await vi.advanceTimersByTimeAsync(330); });
  expect(generate).toHaveBeenCalledTimes(1);
  expect(play).toHaveBeenCalledTimes(2);
  act(() => { result.current.noteOn(67,81,"keys"); result.current.noteOff(67,"keys"); });
  expect(generate.mock.calls[0][1].aborted).toBe(true);
  await act(async () => { await vi.advanceTimersByTimeAsync(2100); });
  expect(generate.mock.calls[1][0]).toHaveLength(3);
  expect(play.mock.calls.map(c => c[0])).toEqual([48,55,67,71]);
});

it("retains the original phrase if a human resumes after confirmation but before sound", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({json:async () => ({engine:"browser_amt"})}));
  vi.spyOn(BrowserModel.prototype,"activate").mockResolvedValue(undefined);
  vi.spyOn(PianoEngine.prototype,"unlock").mockResolvedValue(undefined);
  const played=vi.spyOn(PianoEngine.prototype,"noteOn").mockResolvedValue(undefined);
  const generate=vi.spyOn(BrowserModel.prototype,"generate").mockImplementation(async (notes,_signal,emit) => {
    await new Promise(resolve=>setTimeout(resolve,1600));
    emit({midi:notes.length===3?74:76,start:0,duration:.15,velocity:90});
    return {engine:"controlled_amt",engineStatus:"ready",fallbackReason:null};
  });
  const {result}=renderHook(()=>useDialogueSession("floating"));
  await act(async()=>{await result.current.arm();});
  act(()=>[48,52,55].forEach(m=>result.current.noteOn(m,85,"midi")));
  await act(async()=>{await vi.advanceTimersByTimeAsync(650);});
  act(()=>[48,52,55].forEach(m=>result.current.noteOff(m,"midi")));
  await act(async()=>{await vi.advanceTimersByTimeAsync(750);});
  expect(result.current.state.phase).toBe("understanding");
  act(()=>{result.current.noteOn(68,88,"midi");result.current.noteOff(68,"midi");});
  expect(generate.mock.calls[0][1].aborted).toBe(true);
  await act(async()=>{await vi.advanceTimersByTimeAsync(2600);});
  expect(generate.mock.calls[1][0].map(n=>n.midi)).toEqual([48,52,55,68]);
  expect(played.mock.calls.map(c=>c[0])).toEqual([48,52,55,68,76]);
});

it("keeps the full bass note under changing right-hand notes in the model prompt", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ json: async () => ({ engine: "browser_amt" }) }));
  vi.spyOn(BrowserModel.prototype, "activate").mockResolvedValue(undefined);
  vi.spyOn(PianoEngine.prototype, "unlock").mockResolvedValue(undefined);
  vi.spyOn(PianoEngine.prototype, "noteOn").mockResolvedValue(undefined);
  const generate = vi.spyOn(BrowserModel.prototype, "generate").mockImplementation(async (_call, _signal, emit) => {
    emit({ midi: 60, start: 0.1, duration: 0.25, velocity: 92 });
    return { engine: "controlled_amt", engineStatus: "ready", fallbackReason: null };
  });
  const { result } = renderHook(() => useDialogueSession("floating"));
  await act(async () => { await result.current.arm(); });
  act(() => { [33, 60, 64].forEach(p => result.current.noteOn(p, 85, "midi")); });
  await act(async () => { await vi.advanceTimersByTimeAsync(200); });
  act(() => {
    [60, 64].forEach(p => result.current.noteOff(p, "midi"));
    [62, 65].forEach(p => result.current.noteOn(p, 85, "midi"));
  });
  await act(async () => { await vi.advanceTimersByTimeAsync(200); });
  act(() => { [62, 65].forEach(p => result.current.noteOff(p, "midi")); });
  await act(async () => { await vi.advanceTimersByTimeAsync(1600); });
  expect(generate).not.toHaveBeenCalled();
  act(() => { result.current.noteOff(33, "midi"); });
  await act(async () => { await vi.advanceTimersByTimeAsync(400); });
  const input = generate.mock.calls[0][0];
  expect(input).toHaveLength(5);
  const bass = input.find(note => note.midi === 33)!;
  expect(bass.end - bass.start).toBeCloseTo(2, 2);
});
