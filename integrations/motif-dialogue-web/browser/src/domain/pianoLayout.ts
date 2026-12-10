// Positions are measured in white-key widths. Accidentals sit on the seams.
const CENTERS = [0.5, 1, 1.5, 2, 2.5, 3.5, 4, 4.5, 5, 5.5, 6, 6.5];
const NAMES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"];
// Pitch-specific ink and key washes from the supplied floating-piano reference.
const PALETTE = [
  ["#c06c64", "#fdf2f1"], ["#b56576", "#fbf2f4"], ["#cc8b65", "#fdf6f0"], ["#c99b63", "#fcf7f0"],
  ["#b89f5d", "#fbf9f0"], ["#6b9e78", "#f2f8f4"], ["#5d9689", "#f1f7f6"], ["#5c8ea6", "#f1f6f9"],
  ["#6482ad", "#f2f5fa"], ["#7575a8", "#f4f4fa"], ["#8d72a6", "#f6f3f9"], ["#a86e8e", "#faf3f7"],
];

export const isBlackKey = (midi: number) => Number.isInteger(CENTERS[midi % 12]);
export const noteName = (midi: number) => NAMES[midi % 12] + (Math.floor(midi / 12) - 1);
export const keyCenter = (midi: number) => Math.floor(midi / 12) * 7 + CENTERS[midi % 12];
export const pitchColor = (midi: number) => PALETTE[midi % 12][0];
export const pitchTint = (midi: number) => PALETTE[midi % 12][1];

export interface KeyboardRange { first: number; last: number }

export function octaveRange(firstOctave: number, octaves: number): KeyboardRange {
  const octave = Math.max(0, Math.min(11 - octaves, firstOctave));
  return { first: 12 * octave, last: Math.min(127, 12 * (octave + octaves)) };
}

// A MIDI chord can span several registers. Keep every sounding or floating
// pitch on its own key and move the view only when a new attack requires it.
export function fitRange(current: KeyboardRange, octaves: number, pitches: number[]): KeyboardRange {
  if (pitches.every((pitch) => pitch >= current.first && pitch <= current.last)) return current;
  const low = Math.floor(Math.min(...pitches) / 12);
  const high = Math.ceil(Math.max(...pitches) / 12);
  const count = Math.max(octaves, high - low);
  const first = Math.max(high - count, Math.min(low, current.first / 12));
  return octaveRange(first, count);
}
