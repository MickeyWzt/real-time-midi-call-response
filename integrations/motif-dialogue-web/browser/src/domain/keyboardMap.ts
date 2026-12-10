import type { KeyBinding } from "./types";

const ROWS = [
  { keys: ["q", "w", "e", "r", "t", "y", "u"], midi: [48, 50, 52, 53, 55, 57, 59] },
  { keys: ["a", "s", "d", "f", "g", "h", "j"], midi: [60, 62, 64, 65, 67, 69, 71] },
  { keys: ["z", "x", "c", "v", "b", "n", "m"], midi: [72, 74, 76, 77, 79, 81, 83] },
] as const;

const SHARPABLE_PITCH_CLASSES = new Set([0, 2, 5, 7, 9]);
const KEY_TO_MIDI = new Map<string, number>();

for (const row of ROWS) {
  row.keys.forEach((key, index) => KEY_TO_MIDI.set(key, row.midi[index]));
}

export const COMPUTER_KEY_ROWS = ROWS;

export type KeyboardLayout = "floating" | "three-row";

// In chromatic order from C4 through C6, as printed on the floating piano.
const FLOATING_KEYS = ["a", "w", "s", "e", "d", "f", "t", "g", "y", "h", "u", "j",
  "k", "o", "l", "p", ";", "'", "]", "z", "x", "c", "v", "b", "n"];

export function getComputerKeyBinding(event: KeyboardEvent, layout: KeyboardLayout = "three-row"): KeyBinding | null {
  if (event.repeat || event.ctrlKey || event.altKey || event.metaKey) return null;

  const key = event.key.toLowerCase();
  if (layout === "floating") {
    const index = FLOATING_KEYS.indexOf(key);
    return index < 0 ? null : { key, midi: 60 + index, label: key.toUpperCase(), shifted: false };
  }
  const baseMidi = KEY_TO_MIDI.get(key);
  if (baseMidi === undefined) return null;

  if (event.shiftKey) {
    if (!SHARPABLE_PITCH_CLASSES.has(baseMidi % 12)) return null;
    return { key, midi: baseMidi + 1, label: `⇧${key.toUpperCase()}`, shifted: true };
  }

  return { key, midi: baseMidi, label: key.toUpperCase(), shifted: false };
}

export function getDisplayBinding(midi: number, layout: KeyboardLayout = "three-row"): KeyBinding | null {
  if (layout === "floating") {
    const key = FLOATING_KEYS[midi - 60];
    return key ? { key, midi, label: key.toUpperCase(), shifted: false } : null;
  }
  for (const [key, baseMidi] of KEY_TO_MIDI) {
    if (baseMidi === midi) {
      return { key, midi, label: key.toUpperCase(), shifted: false };
    }
    if (baseMidi + 1 === midi && SHARPABLE_PITCH_CLASSES.has(baseMidi % 12)) {
      return { key, midi, label: `⇧${key.toUpperCase()}`, shifted: true };
    }
  }
  return null;
}
