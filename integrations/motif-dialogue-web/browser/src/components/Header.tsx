import { useEffect, useRef, useState, type ReactNode } from "react";
import type { Timbre } from "../audio/PianoEngine";
import { noteName } from "../domain/pianoLayout";
import type { PianoFeedback } from "../session/PianoFeedback";
import { InstrumentIcon } from "./InstrumentIcon";

interface HeaderProps {
  feedback: PianoFeedback;
  timbre: Timbre;
  onTimbre: (value: Timbre) => void;
  demoPlaying: boolean;
  onDemo: () => void;
  children: ReactNode;
}

function PitchHint({ feedback }: { feedback: PianoFeedback }) {
  const [pitch, setPitch] = useState<number>();
  useEffect(() => feedback.subscribe(event => {
    if (event.type === "press") setPitch(event.midi);
    if (event.type === "clear") setPitch(undefined);
  }), [feedback]);
  return <span className="note-hint">{pitch === undefined
    ? <><span className="wide-hint">点击琴键，或按 A 开始</span><span className="narrow-hint">轻触琴键</span></>
    : noteName(pitch)}</span>;
}

export function Header({ feedback, timbre, onTimbre, demoPlaying, onDemo, children }: HeaderProps) {
  const settings = useRef<HTMLDetailsElement>(null);
  useEffect(() => {
    const outside = (event: PointerEvent) => {
      const panel = settings.current;
      if (panel?.open && !panel.contains(event.target as Node)) panel.open = false;
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || !settings.current?.open) return;
      settings.current.open = false;
      settings.current.querySelector("summary")?.focus();
    };
    document.addEventListener("pointerdown", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("keydown", escape);
    };
  }, []);
  return <header className="piano-header">
    <div className="identity">
      <h1>Music Dialogue</h1>
      <PitchHint feedback={feedback} />
    </div>
    <div className="header-actions">
      <label className="timbre-select"><span className="sr-only">音色</span>
        <select value={timbre} onChange={(event) => onTimbre(event.target.value as Timbre)}>
          <option value="piano">钢琴</option><option value="musicbox">八音盒</option><option value="epiano">柔和电钢</option>
        </select><InstrumentIcon name="down" />
      </label>
      <button className="demo-button" type="button" onClick={onDemo} aria-pressed={demoPlaying}>
        <InstrumentIcon name={demoPlaying ? "stop" : "play"} />{demoPlaying ? "停止试听" : "试听一段"}
      </button>
      <details className="settings" ref={settings}>
        <summary title="演奏设置" aria-label="演奏设置"><InstrumentIcon name="settings" /></summary>
        <div className="settings-panel">{children}</div>
      </details>
    </div>
  </header>;
}
