import { useCallback, useEffect, useRef, useState } from "react";

// The short canon excerpt from the reference. Each entry is one audible attack.
const melody = [
  76, 74, 72, 71, 69, 67, 69, 71,
  72, 76, 79, 76, 71, 74, 79, 74, 69, 72, 76, 72, 67, 71, 74, 71,
  65, 69, 72, 69, 64, 67, 72, 67, 65, 69, 74, 69, 67, 71, 74, 79, 84,
];

export function usePianoDemo(
  noteOn: (midi: number, velocity: number, input: string) => void,
  noteOff: (midi: number, input: string) => void,
) {
  const [playing, setPlaying] = useState(false);
  const callbacks = useRef({ noteOn, noteOff });
  callbacks.current = { noteOn, noteOff };
  const held = useRef<number | null>(null);
  const next = useRef<number | undefined>(undefined);
  const release = useRef<number | undefined>(undefined);

  const releaseKey = useCallback(() => {
    if (held.current !== null) callbacks.current.noteOff(held.current, "demo");
    held.current = null;
  }, []);
  const stop = useCallback(() => {
    window.clearTimeout(next.current);
    window.clearTimeout(release.current);
    releaseKey();
    setPlaying(false);
  }, [releaseKey]);

  const start = () => {
    stop();
    setPlaying(true);
    let index = 0;
    const step = () => {
      if (index === melody.length) { stop(); return; }
      const midi = melody[index];
      const beats = index < 8 ? 2 : index === melody.length - 1 ? 3 : 1;
      const duration = beats * 380;
      held.current = midi;
      callbacks.current.noteOn(midi, 78, "demo");
      release.current = window.setTimeout(releaseKey, Math.min(duration * .75, 300));
      index++;
      next.current = window.setTimeout(step, duration);
    };
    step();
  };

  useEffect(() => {
    const visibility = () => { if (document.hidden) stop(); };
    window.addEventListener("blur", stop);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      window.removeEventListener("blur", stop);
      document.removeEventListener("visibilitychange", visibility);
      stop();
    };
  }, [stop]);
  return { playing, start, stop };
}
