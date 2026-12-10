import { describe, expect, it } from "vitest";
import { getComputerKeyBinding, getDisplayBinding } from "./keyboardMap";

const event = (key: string, shiftKey = false, repeat = false) =>
  ({ key, shiftKey, repeat } as KeyboardEvent);

describe("computer keyboard map", () => {
  it("plays the printed shortcut on all 25 floating-piano keys", () => {
    const labels = ["A", "W", "S", "E", "D", "F", "T", "G", "Y", "H", "U", "J",
      "K", "O", "L", "P", ";", "'", "]", "Z", "X", "C", "V", "B", "N"];
    labels.forEach((label, offset) => {
      expect(getDisplayBinding(60 + offset, "floating")?.label).toBe(label);
      expect(getComputerKeyBinding(event(label), "floating")?.midi).toBe(60 + offset);
    });
    expect(getComputerKeyBinding(event("a", false, true), "floating")).toBeNull();
  });

  it("starts each row at the agreed octave", () => {
    expect(getComputerKeyBinding(event("q"))?.midi).toBe(48);
    expect(getComputerKeyBinding(event("a"))?.midi).toBe(60);
    expect(getComputerKeyBinding(event("z"))?.midi).toBe(72);
  });

  it("maps each row to diatonic notes", () => {
    expect(getComputerKeyBinding(event("u"))?.midi).toBe(59);
    expect(getComputerKeyBinding(event("j"))?.midi).toBe(71);
    expect(getComputerKeyBinding(event("m"))?.midi).toBe(83);
  });

  it("uses shift for valid accidentals", () => {
    expect(getComputerKeyBinding(event("a", true))?.midi).toBe(61);
    expect(getComputerKeyBinding(event("s", true))?.midi).toBe(63);
    expect(getComputerKeyBinding(event("f", true))?.midi).toBe(66);
  });

  it("does not invent E-sharp or B-sharp bindings", () => {
    expect(getComputerKeyBinding(event("d", true))).toBeNull();
    expect(getComputerKeyBinding(event("j", true))).toBeNull();
  });

  it("ignores auto-repeat and unrelated keys", () => {
    expect(getComputerKeyBinding(event("a", false, true))).toBeNull();
    expect(getComputerKeyBinding(event("Escape"))).toBeNull();
  });
});
