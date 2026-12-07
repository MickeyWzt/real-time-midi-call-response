import { act, cleanup, renderHook } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { PianoEngine } from "../audio/PianoEngine";
import * as responseClient from "../api/responseClient";
import { isGuitarBridge, isGuitarReply } from "../input/midiMessages";
import { GuitarReplyOutput } from "../input/GuitarReplyOutput";
import { useDialogueSession } from "./useDialogueSession";

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it("captures the guitar, sends its answer back to the sampler and still monitors a selected keyboard", async () => {
  vi.useFakeTimers();
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({json: async () => ({status: "ready"})}));
  const input = (id: string, name: string) => ({
    id, name, state: "connected", onmidimessage: null as null | ((event: {data: Uint8Array}) => void),
  });
  const guitar = input("g", "MFP Guitar 1"), keys = input("k", "Stage keyboard");
  const sendReply = vi.fn();
  const reply = {...input("r", "MFP Guitar Reply 2"), send: sendReply};
  vi.stubGlobal("navigator", {requestMIDIAccess: async () => ({
    inputs: new Map([[guitar.id, guitar], [keys.id, keys], [reply.id, reply]]),
    outputs: new Map([[reply.id, reply]]),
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
  expect(result.current.midi.inputs.map(port => port.id)).toEqual(["g", "k"]);
  expect(sendReply.mock.calls.map(([bytes]) => bytes)).toEqual([[0x90, 72, 84], [0x80, 72, 0]]);
  expect(sound).not.toHaveBeenCalled();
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
  expect(isGuitarReply("MFP Guitar Reply:MFP Guitar Reply 129:0")).toBe(true);
  expect(isGuitarBridge("MFP Guitar Reply 1")).toBe(false);
  expect(isGuitarReply("MFP Guitar Reply Synth")).toBe(false);
});

it("handles a missing return port, overlapping notes, panic and disconnect", () => {
  const output = new GuitarReplyOutput();
  const a = Symbol(), b = Symbol(), send = vi.fn();
  expect(output.noteOn(60, 75, a)).toBe(false);
  output.connect({send, state: "connected"} as unknown as MIDIOutput);
  output.noteOn(60, 75, a);
  output.noteOn(60, 84, b);
  output.noteOff(60, a);
  expect(send).toHaveBeenCalledTimes(2);
  output.connect(undefined);
  expect(send).toHaveBeenLastCalledWith([0xb0, 120, 0]);
  expect(output.noteOn(60, 84, b)).toBe(false);
});
