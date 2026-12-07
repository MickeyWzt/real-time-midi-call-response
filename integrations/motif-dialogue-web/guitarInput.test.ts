import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { PianoEngine } from "../audio/PianoEngine";
import * as responseClient from "../api/responseClient";
import { isGuitarBridge } from "../input/midiMessages";
import { useDialogueSession } from "./useDialogueSession";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("captures the guitar silently, plays the response and still monitors a selected keyboard", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({json: async () => ({status: "ready"})}));
  const input = (id: string, name: string) => ({
    id, name, state: "connected", onmidimessage: null as null | ((event: {data: Uint8Array}) => void),
  });
  const guitar = input("g", "MFP Guitar 1"), keys = input("k", "Stage keyboard");
  vi.stubGlobal("navigator", {requestMIDIAccess: async () => ({
    inputs: new Map([[guitar.id, guitar], [keys.id, keys]]),
  })});
  vi.spyOn(PianoEngine.prototype, "unlock").mockResolvedValue(undefined);
  const sound = vi.spyOn(PianoEngine.prototype, "noteOn").mockResolvedValue(undefined);
  const generate = vi.spyOn(responseClient, "requestEnhancedResponseStream").mockImplementation(
    async (_notes, _intent, _signal, emit) => {
      emit({midi: 72, velocity: 84, start: 0, duration: 0.1});
      return {engine: "controlled_amt", engineStatus: "ready", fallbackReason: null};
    });
  const {result} = renderHook(() => useDialogueSession("floating"));
  await act(async () => { await result.current.arm(); result.current.midi.connect(); });
  const send = (pitch: number, velocity: number) => act(() =>
    guitar.onmidimessage!({data: new Uint8Array([0x90, pitch, velocity])}));
  send(52, 70);
  expect([...result.current.feedback.heldPitches]).toEqual([52]);
  send(52, 0);
  await act(async () => { await vi.advanceTimersByTimeAsync(160); });
  send(57, 92);
  send(57, 0);
  expect([...result.current.feedback.heldPitches]).toEqual([]);
  expect(sound).not.toHaveBeenCalled();
  await act(async () => { await vi.advanceTimersByTimeAsync(2400); });
  expect(generate.mock.calls[0][0].map(n => [n.midi, n.velocity])).toEqual([[52, 70], [57, 92]]);
  expect(sound).toHaveBeenCalledWith(72, 84, expect.any(Symbol));
  act(() => result.current.midi.select("k"));
  act(() => keys.onmidimessage!({data: new Uint8Array([0x90, 60, 81])}));
  expect(sound).toHaveBeenCalledWith(60, 81, "midi-k-0:60");
});

it("recognizes platform decorations and preserves similarly named instruments", () => {
  for (const name of ["MFP Guitar", "MFP Guitar 1", "MFP Guitar:MFP Guitar 129:0", "IAC Driver MFP Guitar"]) {
    expect(isGuitarBridge(name)).toBe(true);
  }
  for (const name of [null, "MFP Guitar Synth", "My MFP Guitar", "MFP Guitarist"]) {
    expect(isGuitarBridge(name)).toBe(false);
  }
});
