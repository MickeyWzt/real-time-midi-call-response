import { localPause, SilenceBoundary } from "../integrations/motif-dialogue-web/browser/src/domain/phrase";
import type { CapturedNote, ScheduledNote } from "../integrations/motif-dialogue-web/browser/src/domain/types";
import type { BrowserModel } from "../integrations/motif-dialogue-web/browser/src/model/BrowserModel";
import { pedalMs, maxPedalMs } from "../integrations/motif-dialogue-web/browser/src/model/pianoPedal";
import { singleLine } from "../integrations/motif-dialogue-web/browser/src/model/texture";
import type { GroupTiming } from "../integrations/motif-dialogue-web/browser/src/model/phraseDecoder";
import type { LiveVariant } from "../integrations/motif-dialogue-web/browser/src/model/variants";

type Key = string | number;
type Call = { notes: CapturedNote[]; seed: number };
type Callbacks = {
  play: (note: ScheduledNote) => { release: (pedal: number) => void; cancel: () => void };
  status: (text: string) => void;
  failure: (message: string) => void;
  changed: () => void;
};
type Performance = { notes: ScheduledNote[]; pedal: boolean; rescue: boolean };
const clock = () => performance.now() / 1000;

// Captured notes use seconds, independently of tempo changes in the piano roll.
// Until the first audible reply, a new strike belongs to the *same* call.
export class LiveSession {
  variant: LiveVariant = "peer";
  delayMs: number | null = null;
  looping = false;
  private call: CapturedNote[] = [];
  private keys = new Map<Key, CapturedNote>();
  private boundary = new SilenceBoundary();
  private restTimer?: number;
  private job?: AbortController;
  private timers = new Set<number>();
  private voices = new Set<ReturnType<Callbacks["play"]>>();
  private last?: Call;
  private answer?: Performance;
  private sounding = false;

  constructor(private model: Pick<BrowserModel, "generate" | "prime">, private ui: Callbacks) {}
  // Decoding may finish during the pause before the first audible note.
  // Switching in that gap would discard this call or replay the previous one.
  get canSelect() { return !this.keys.size && (this.sounding || (!this.job && this.call.length < 2)); }
  get canReplay() { return !!this.last && this.canSelect; }
  get canLoop() { return !!this.answer && !this.keys.size; }
  get busy() { return !!this.job; }

  down(key: Key, midi: number, velocity: number) {
    if (this.looping || this.keys.has(key)) return;
    this.interrupt();
    const start = clock();
    const note = { midi, velocity, start, end: start };
    this.keys.set(key, note);
    this.boundary.observeOnset(start);
    this.ui.status("Listening");
    this.ui.changed();
  }

  up(key: Key) {
    const note = this.keys.get(key);
    if (!note) return;
    this.keys.delete(key);
    note.end = Math.max(note.start + .01, clock());
    this.call.push(note);
    const earliest = Math.min(...Array.from(this.keys.values(), n => n.start));
    if (note.start < earliest && this.call.length <= 339) {
      this.model.prime(this.call.filter(n => n.start < earliest), this.variant);
    }
    if (this.keys.size) return;
    this.ui.changed();
    if (this.call.length < 2) {
      this.restTimer = window.setTimeout(() => this.resetCall(), 1000 * this.boundary.cutoffSeconds + 150);
      return;
    }
    const notes = [...this.call].sort((a, b) => a.start - b.start);
    const rest = this.delayMs ?? 1000 * localPause(notes, this.boundary.cutoffSeconds);
    const lead = notes.every(n => n.midi === note.midi) ? 180 : 70;
    this.restTimer = window.setTimeout(() => {
      this.generate({ notes, seed: crypto.getRandomValues(new Uint32Array(1))[0] }, note.end * 1000 + rest);
    }, Math.min(lead, rest));
  }

  // Loading a model in the middle of the first call must not lose its key-ups.
  submit(notes: CapturedNote[]) {
    if (notes.length < 2) return;
    this.interrupt();
    this.resetCall();
    for (const n of notes) this.boundary.observeOnset(n.start);
    this.call = [...notes];
    const rest = this.delayMs ?? 1000 * localPause(notes, this.boundary.cutoffSeconds);
    this.generate({ notes, seed: crypto.getRandomValues(new Uint32Array(1))[0] },
      Math.max(...notes.map(n => n.end)) * 1000 + rest);
  }

  replay() {
    if (!this.last || this.keys.size) return;
    this.interrupt();
    this.resetCall();
    this.generate(this.last, performance.now());
  }

  toggleLoop() {
    if (this.looping) {
      this.interrupt();
      this.ui.status("Listening");
    } else if (this.answer && !this.keys.size) {
      this.looping = true;
      if (!this.job) {
        this.resetCall();
        this.job = new AbortController();
        this.playAgain(this.answer);
      }
    }
    this.ui.changed();
  }

  private after(ms: number, fn: () => void) {
    const id = window.setTimeout(() => { this.timers.delete(id); fn(); }, Math.max(0, ms));
    this.timers.add(id);
  }

  private resetCall() {
    this.call = [];
    this.keys.clear();
    this.boundary.reset();
  }

  private interrupt() {
    window.clearTimeout(this.restTimer);
    this.job?.abort();
    this.job = undefined;
    this.looping = this.sounding = false;
    for (const id of this.timers) window.clearTimeout(id);
    this.timers.clear();
    for (const voice of this.voices) voice.cancel();
    this.voices.clear();
  }

  stop(forget = true) {
    this.interrupt();
    this.resetCall();
    if (forget) this.last = this.answer = undefined;
    this.ui.changed();
  }

  select(variant: LiveVariant) {
    if (variant === this.variant) return;
    this.variant = variant;
    this.answer = undefined;
    this.stop(false);
  }

  private schedule(group: ScheduledNote[], at: number, played: ScheduledNote[], result: Performance, input?: Call) {
    this.after(at - performance.now(), () => {
      if (!this.sounding) {
        this.sounding = true;
        this.resetCall();
        if (input) this.last = input;
        this.ui.status(result.rescue ? "Motif fallback" : "Replying");
        this.ui.changed();
      }
      played.push(...group);
      // One timer for each distinct onset, including all voices of a chord.
      for (const note of group) {
        const voice = this.ui.play(note);
        this.voices.add(voice);
        this.after(1000 * note.duration, () => {
          const pedal = result.pedal ? pedalMs(note, played) : 0;
          voice.release(pedal);
          if (pedal) this.after(pedal, () => this.voices.delete(voice));
          else this.voices.delete(voice);
        });
      }
    });
  }

  private finish(result: Performance, end: number) {
    this.after(end - performance.now() + (result.pedal ? maxPedalMs + 30 : 150), () => {
      this.sounding = false;
      if (this.looping) this.playAgain(result);
      else {
        this.job = undefined;
        this.ui.status("Listening");
        this.ui.changed();
      }
    });
  }

  private playAgain(result: Performance) {
    const played: ScheduledNote[] = [];
    const start = performance.now();
    for (const group of byOnset(result.notes)) {
      this.schedule(group, start + group[0].start * 1000, played, result);
    }
    this.finish(result, start + 1000 * Math.max(...result.notes.map(n => n.start + n.duration)));
  }

  private async generate(input: Call, earliest: number) {
    const job = this.job = new AbortController();
    const notes = input.notes;
    this.answer = undefined;
    const result: Performance = {
      notes: [], rescue: false,
      pedal: !singleLine(notes) && notes.some(n => n.midi !== notes[0].midi),
    };
    const played: ScheduledNote[] = [];
    let pending: ScheduledNote[] = [];
    let start = 0, end = 0;
    this.ui.changed();
    this.after(earliest - performance.now(), () => { if (!this.sounding) this.ui.status("Thinking"); });

    const flush = (timing?: GroupTiming) => {
      if (!pending.length || job.signal.aborted) return;
      const now = performance.now();
      if (!start) {
        let lead = 0;
        if (timing?.intervalMs) {
          const { decodeMs, intervalMs } = timing;
          const span = Math.max(...notes.map(n => n.end)) - notes[0].start;
          const work = decodeMs * Math.min(notes.length, 64) / pending.length;
          const backlog = pending.length < 3 ? 0 : work - 1000 * Math.min(8, Math.max(2, span));
          lead = Math.max(0, Math.min(650, 1.75 * decodeMs - intervalMs), Math.min(1750, backlog));
        }
        start = Math.max(earliest, now + lead);
      }
      start = Math.max(start, now - pending[0].start * 1000);
      for (const group of byOnset(pending)) {
        this.schedule(group, start + group[0].start * 1000, played, result, input);
      }
      end = Math.max(end, ...pending.map(n => start + 1000 * (n.start + n.duration)));
      pending = [];
    };
    try {
      const response = await this.model.generate(notes, job.signal, (note, timing) => {
        if (job.signal.aborted) return;
        pending.push(note);
        result.notes.push(note);
        if (timing) flush(timing);
      }, { variant: this.variant, seed: input.seed });
      if (job.signal.aborted) return;
      if (!result.notes.length) throw new Error("No reply was generated.");
      result.rescue = response.engine === "motif_fallback";
      flush();
      if (result.rescue && this.sounding) this.ui.status("Motif fallback");
      this.answer = result;
      this.ui.changed();
      this.finish(result, end);
    } catch (err) {
      if (job.signal.aborted) return;
      this.stop(false);
      this.ui.failure(err instanceof Error ? err.message : "Could not generate a reply.");
    }
  }
}

function byOnset(notes: ScheduledNote[]) {
  const groups = new Map<number, ScheduledNote[]>();
  for (const note of notes) {
    if (!groups.has(note.start)) groups.set(note.start, []);
    groups.get(note.start)!.push(note);
  }
  return groups.values();
}
