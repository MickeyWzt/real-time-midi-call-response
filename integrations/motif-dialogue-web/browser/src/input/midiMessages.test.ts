import { describe, expect, it } from "vitest";
import { parseMidiMessage } from "./midiMessages";

describe("parseMidiMessage", () => {
  it("parses note on with channel and velocity", () => {
    expect(parseMidiMessage(new Uint8Array([0x92, 64, 101]))).toEqual({
      type: "note-on",
      channel: 2,
      midi: 64,
      velocity: 101,
    });
  });

  it("normalizes zero-velocity note on to note off", () => {
    expect(parseMidiMessage(new Uint8Array([0x90, 60, 0]))).toEqual({
      type: "note-off",
      channel: 0,
      midi: 60,
      velocity: 0,
    });
  });

  it("parses explicit note off", () => {
    expect(parseMidiMessage(new Uint8Array([0x81, 59, 32]))).toEqual({
      type: "note-off",
      channel: 1,
      midi: 59,
      velocity: 32,
    });
  });

  it("parses sustain pedal CC64", () => {
    expect(parseMidiMessage(new Uint8Array([0xb0, 64, 127]))).toEqual({
      type: "sustain",
      channel: 0,
      down: true,
      value: 127,
    });
    expect(parseMidiMessage(new Uint8Array([0xb0, 64, 12]))?.type).toBe("sustain");
    expect(parseMidiMessage(new Uint8Array([0xb0, 64, 12]))).toMatchObject({ down: false });
  });

  it("ignores unrelated and truncated messages", () => {
    expect(parseMidiMessage(new Uint8Array([0xe0, 0, 64]))).toBeNull();
    expect(parseMidiMessage(new Uint8Array([0x90, 60]))).toBeNull();
  });
});
