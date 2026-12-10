type Voice = string | symbol;
type KeyEvent = { type: "press" | "release"; midi: number } | { type: "clear" };
type Listener = (event: KeyEvent) => void;

/** A sounding attack drives the key and its glyph in the same input callback. */
export class PianoFeedback {
  private readonly voices = new Map<Voice, number>();
  private readonly listeners = new Set<Listener>();

  subscribe(listener: Listener) {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  }

  get heldPitches() { return this.voices.values(); }

  isDown(midi: number) {
    for (const pitch of this.heldPitches) if (pitch === midi) return true;
    return false;
  }

  press(voice: Voice, midi: number) {
    this.voices.set(voice, midi);
    this.emit({ type: "press", midi });
  }

  release(voice: Voice) {
    const midi = this.voices.get(voice);
    if (midi === undefined) return false;
    this.voices.delete(voice);
    if (!this.isDown(midi)) this.emit({ type: "release", midi });
    return true;
  }

  clear() {
    this.voices.clear();
    this.emit({ type: "clear" });
  }

  private emit(event: KeyEvent) {
    for (const listener of this.listeners) listener(event);
  }
}
