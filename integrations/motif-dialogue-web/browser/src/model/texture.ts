import type { CapturedNote } from "../domain/types";

// Allow a small legato overlap. An attacked chord or a sustained lower
// voice makes the texture ambiguous, so it keeps full polyphony.
export function singleLine(notes: CapturedNote[]) {
  if (notes.length < 3) return false;
  const sorted = [...notes].sort((a, b) => a.start - b.start);
  let end = -Infinity;
  for (let i = 0; i < sorted.length; i++) {
    const note = sorted[i];
    if (i && (note.start - sorted[i - 1].start < .04 || end - note.start > .06)) return false;
    end = Math.max(end, note.end);
  }
  return true;
}
