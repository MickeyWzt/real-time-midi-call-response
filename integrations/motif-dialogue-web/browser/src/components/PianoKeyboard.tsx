import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type PointerEvent, type ReactNode } from "react";
import { getDisplayBinding, type KeyboardLayout } from "../domain/keyboardMap";
import { fitRange, isBlackKey, keyCenter, noteName, octaveRange, pitchColor, pitchTint } from "../domain/pianoLayout";
import type { PianoFeedback } from "../session/PianoFeedback";
import { FloatingNotes } from "../visual/FloatingNotes";
import { InstrumentIcon } from "./InstrumentIcon";

interface PianoKeyboardProps {
  layout: KeyboardLayout;
  showLabels: boolean;
  feedback: PianoFeedback;
  onNoteOn: (midi: number, velocity: number, input: string) => void;
  onNoteOff: (midi: number, input: string) => void;
  children: ReactNode;
}

const compactQuery = "(max-width: 720px)";
const defaultRange = (compact: boolean, layout: KeyboardLayout) =>
  !compact && layout === "three-row" ? { first: 48, last: 83 } : octaveRange(5, compact ? 1 : 2);

export function PianoKeyboard({ layout, showLabels, feedback, onNoteOn, onNoteOff, children }: PianoKeyboardProps) {
  const [compact, setCompact] = useState(() => matchMedia(compactQuery).matches);
  const [range, setRange] = useState(() => defaultRange(compact, layout));
  const canvas = useRef<HTMLCanvasElement>(null);
  const field = useRef<FloatingNotes | null>(null);
  const manual = useRef<HTMLDivElement>(null);
  const pointers = useRef(new Map<number, number | null>());
  const buttonKeys = useRef(new Map<string, number>());
  const octaves = compact ? 1 : layout === "floating" ? 2 : 3;

  useEffect(() => {
    const media = matchMedia(compactQuery);
    const resize = () => {
      setCompact(media.matches);
      setRange(defaultRange(media.matches, layout));
    };
    resize();
    media.addEventListener("change", resize);
    return () => media.removeEventListener("change", resize);
  }, [layout]);

  useEffect(() => {
    const clear = () => { pointers.current.clear(); buttonKeys.current.clear(); };
    const visibility = () => { if (document.hidden) clear(); };
    window.addEventListener("blur", clear);
    document.addEventListener("visibilitychange", visibility);
    return () => {
      window.removeEventListener("blur", clear);
      document.removeEventListener("visibilitychange", visibility);
    };
  }, []);

  const notes = Array.from({ length: range.last - range.first + 1 }, (_, index) => range.first + index);
  const whiteCount = notes.filter((midi) => !isBlackKey(midi)).length;
  const leftEdge = keyCenter(range.first) - 0.5;

  useLayoutEffect(() => {
    const surface = canvas.current!;
    const renderer = new FloatingNotes(surface);
    field.current = renderer;
    const { width, height } = surface.getBoundingClientRect();
    renderer.resize(width, height);
    const observer = new ResizeObserver(([entry]) => renderer.resize(entry.contentRect.width, entry.contentRect.height));
    observer.observe(surface);
    return () => { observer.disconnect(); renderer.clear(); field.current = null; };
  }, []);

  useLayoutEffect(() => {
    const renderer = field.current!;
    renderer.setRange(leftEdge, whiteCount);
    const keybed = manual.current!;
    return feedback.subscribe(event => {
      if (event.type === "clear") {
        renderer.clear();
        keybed.querySelectorAll('[aria-pressed="true"]').forEach(key => key.setAttribute("aria-pressed", "false"));
        return;
      }
      const pressed = event.type === "press";
      keybed.querySelector(`button[data-midi="${event.midi}"]`)?.setAttribute("aria-pressed", String(pressed));
      if (!pressed) return;
      renderer.press(event.midi);
      if (event.midi < range.first || event.midi > range.last) {
        const pitches = [...feedback.heldPitches, ...renderer.pitches];
        setRange(current => fitRange(current, octaves, pitches));
      }
    });
  }, [feedback, leftEdge, octaves, range, whiteCount]);

  const changeOctave = (direction: number) => setRange(octaveRange(range.first / 12 + direction, octaves));
  const releasePointer = (event: PointerEvent<HTMLDivElement>) => {
    const pitch = pointers.current.get(event.pointerId);
    pointers.current.delete(event.pointerId);
    if (pitch != null) onNoteOff(pitch, `pointer-${event.pointerId}`);
  };
  const glide = (event: PointerEvent<HTMLDivElement>) => {
    if (!pointers.current.has(event.pointerId)) return;
    const key = document.elementFromPoint(event.clientX, event.clientY)?.closest<HTMLButtonElement>("button[data-midi]");
    const pitch = key && event.currentTarget.contains(key) ? Number(key.dataset.midi) : null;
    const previous = pointers.current.get(event.pointerId);
    if (pitch === previous) return;
    const input = `pointer-${event.pointerId}`;
    if (previous != null) onNoteOff(previous, input);
    pointers.current.set(event.pointerId, pitch);
    if (pitch !== null) onNoteOn(pitch, 96, input);
  };

  return <section className="instrument" aria-label="钢琴">
    <div className={`piano-case${showLabels ? "" : " hide-labels"}`}>
      <div ref={manual} className="manual" role="group" aria-label="屏幕琴键" onPointerUp={releasePointer}
        onPointerMove={glide} onPointerCancel={releasePointer} onLostPointerCapture={releasePointer}>
        <canvas ref={canvas} className="note-field" aria-hidden="true" />
        {notes.map((midi) => {
          const black = isBlackKey(midi);
          const name = noteName(midi);
          const binding = getDisplayBinding(midi, layout);
          const center = 100 * (keyCenter(midi) - leftEdge) / whiteCount;
          const width = (black ? 63 : 100) / whiteCount;
          return <button key={midi} type="button" data-midi={midi} aria-pressed={feedback.isDown(midi)}
            aria-label={`${name}${binding ? "，电脑键 " + binding.label : ""}`}
            className={`piano-key ${black ? "black" : "white"}`}
            style={{ left: `${center}%`, width: black ? `${width}%` : `calc(${width}% - 2px)`,
              minWidth: black && compact && whiteCount <= 8 ? 24 : undefined,
              "--key-accent": pitchColor(midi), "--key-tint": pitchTint(midi) } as CSSProperties}
            onPointerDown={(event) => {
              if (event.button !== 0 || pointers.current.has(event.pointerId)) return;
              const manual = event.currentTarget.parentElement!;
              manual.setPointerCapture(event.pointerId);
              pointers.current.set(event.pointerId, midi);
              onNoteOn(midi, 96, `pointer-${event.pointerId}`);
            }}
            onKeyDown={(event) => {
              if (event.key !== " " && event.key !== "Enter") return;
              event.preventDefault();
              if (event.repeat || buttonKeys.current.has(event.key)) return;
              buttonKeys.current.set(event.key, midi);
              onNoteOn(midi, 96, `button-${event.key}`);
            }}
            onKeyUp={(event) => {
              if (!buttonKeys.current.delete(event.key)) return;
              event.preventDefault();
              onNoteOff(midi, `button-${event.key}`);
            }}
            onBlur={() => {
              for (const [key, pitch] of buttonKeys.current) {
                if (pitch !== midi) continue;
                buttonKeys.current.delete(key);
                onNoteOff(midi, `button-${key}`);
              }
            }}
            onClick={(event) => {
              // Assistive technology may activate a button without pointer or key events.
              if (event.detail !== 0) return;
              onNoteOn(midi, 96, "activation");
              onNoteOff(midi, "activation");
            }}>
            <span className="key-label" aria-hidden="true">
              <span className="pitch-label">{name}</span>
              <span className="binding-label">{binding?.label}</span>
            </span>
          </button>;
        })}
      </div>
    </div>
    <div className="instrument-tools">
      <div className="range-control" role="group" aria-label="显示音域">
        <button type="button" aria-label="低一个八度" disabled={range.first === 0} onClick={() => changeOctave(-1)}><InstrumentIcon name="left" /></button>
        <span className="range-label" aria-live="polite">{noteName(range.first)}<i aria-hidden="true">–</i>{noteName(range.last)}</span>
        <button type="button" aria-label="高一个八度" disabled={range.last === 127} onClick={() => changeOctave(1)}><InstrumentIcon name="right" /></button>
      </div>
      <div className="playing-controls">{children}</div>
    </div>
  </section>;
}
