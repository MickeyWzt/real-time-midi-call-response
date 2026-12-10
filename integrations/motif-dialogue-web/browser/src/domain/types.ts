export type DialoguePhase =
  | "idle"
  | "listening"
  | "understanding"
  | "responding";

export type ResponseIntent =
  | "auto"
  | "imitate"
  | "vary"
  | "complete"
  | "question";

export type NoteSource = "human" | "ai";

export interface MidiNoteEvent {
  type: "note-on" | "note-off";
  midi: number;
  velocity: number;
  at: number;
  source: NoteSource;
  channel?: number;
}

export interface CapturedNote {
  midi: number;
  velocity: number;
  start: number;
  end: number;
}

export interface ScheduledNote {
  midi: number;
  velocity: number;
  start: number;
  duration: number;
}

export interface KeyBinding {
  key: string;
  midi: number;
  label: string;
  shifted: boolean;
}
