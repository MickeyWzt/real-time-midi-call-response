import type { CapturedNote, ScheduledNote } from "../domain/types";

// Arrival-time vocabulary from anticipation/config.py and anticipation/vocab.py.
const TICKS = 100;
const DUR = 10_000;
const NOTE = 11_000;
const PITCHES = 128;
const REST = NOTE + 129 * PITCHES;
const AUTOREGRESS = 55_026;
const VOCAB_SIZE = 55_028;
const MAX_EVENTS = 64;
const HISTORY_EVENTS = 339;
const REPAIR_OFFSETS = [2, -2, 3, -3, 5, -5, 7, -7, 1, -1, 12, -12, 0];

type Predict = (tokens: number[]) => Promise<Float32Array>;
type EngineName = "controlled_amt" | "motif_fallback";

interface AmtEvent {
  tick: number;
  durationTicks: number;
  midi: number;
  instrument: number;
}

interface ResponsePlan {
  seconds: number;
  noteCount: number;
  minPitch: number;
  maxPitch: number;
  center: number;
  descending: boolean;
  polyphonic: boolean;
}

const clamp = (n: number, low: number, high: number) => Math.min(high, Math.max(low, n));

function roundEven(n: number) {
  const lower = Math.floor(n);
  return n - lower === 0.5 && lower % 2 === 0 ? lower : Math.round(n);
}

function cleanTail(call: ScheduledNote[], duration: number) {
  let pitch = call[call.length - 1].midi;
  let first = call.length - 1;
  while (first > 0 && call[first - 1].midi === pitch) first--;
  if (call.length - first < 4) {
    const window = call.filter(note => note.start >= duration - 1.5);
    const counts = new Map<number, number>();
    for (const note of window) counts.set(note.midi, (counts.get(note.midi) ?? 0) + 1);
    const mostCommon = [...counts].sort((a, b) => b[1] - a[1])[0];
    if (!mostCommon || mostCommon[1] < 4 || mostCommon[1] < 0.7 * window.length) return call;
    pitch = mostCommon[0];
    first = call.findIndex(note => note.start >= duration - 1.5 && note.midi === pitch);
  }
  let kept = 0;
  return call.filter((note, i) => i < first || note.midi !== pitch || ++kept <= 2);
}

function prepareCall(notes: CapturedNote[]) {
  if (!notes.length) throw new Error("请先弹奏一个乐句。");
  const sorted = [...notes].sort((a, b) => a.start - b.start || a.midi - b.midi);
  const origin = sorted[0].start;
  const call = sorted.map(note => {
    if (!Number.isFinite(note.start) || !Number.isFinite(note.end) ||
        !Number.isInteger(note.midi) || note.midi < 0 || note.midi >= PITCHES ||
        !Number.isFinite(note.velocity)) throw new Error("乐句包含无效的 MIDI 音符。");
    return {
      midi: note.midi, velocity: clamp(roundEven(note.velocity), 1, 127),
      start: note.start - origin, duration: Math.max(0.08, note.end - note.start),
    };
  });
  let duration = 0;
  let low = 127;
  let high = 0;
  let pitchSum = 0;
  let polyphonic = false;
  for (const note of call) {
    if (note.start + 0.005 < duration) polyphonic = true;
    duration = Math.max(duration, note.start + note.duration);
    low = Math.min(low, note.midi);
    high = Math.max(high, note.midi);
    pitchSum += note.midi;
  }
  const plan: ResponsePlan = {
    seconds: clamp(duration, 2, 8),
    noteCount: clamp(call.length, 4, MAX_EVENTS),
    minPitch: clamp(low - 12, 21, 108),
    maxPitch: clamp(high + 12, 21, 108),
    center: roundEven(pitchSum / call.length),
    descending: call[call.length - 1].midi - call[0].midi <= -3,
    polyphonic,
  };
  return { plan, prompt: polyphonic ? call : cleanTail(call, duration) };
}

function rejectedPitch(midi: number, accepted: number[]) {
  if (accepted.at(-1) === midi && accepted.at(-2) === midi) return true;
  const total = accepted.length + 1;
  const samePitch = accepted.filter(pitch => pitch === midi).length + 1;
  return total >= 4 && samePitch / total > 0.35;
}

function repairPitch(original: number, accepted: number[], plan: ResponsePlan) {
  for (const offset of REPAIR_OFFSETS) {
    const pitch = clamp(plan.center + offset, plan.minPitch, plan.maxPitch);
    if (pitch !== accepted.at(-1) && !rejectedPitch(pitch, accepted)) return pitch;
  }
  return clamp(original, plan.minPitch, plan.maxPitch);
}

// Build the masked, temperature-scaled nucleus once per prefix. Rejected
// events can be resampled without running the same Transformer forward again.
function sampler(logits: Float32Array, first: number, end: number, fallback: number, random: () => number,
  instruments?: Set<number>, allowRest = true, register?: ResponsePlan) {
  if (logits.length !== VOCAB_SIZE) throw new Error("模型输出与 AMT 词表不匹配。");
  const ids: number[] = [];
  for (let id = first; id < end; id++) {
    if (id >= NOTE && instruments && !instruments.has(Math.floor((id - NOTE) / PITCHES))) continue;
    if (register && ((id - NOTE) % PITCHES < register.minPitch || (id - NOTE) % PITCHES > register.maxPitch)) continue;
    if (logits[id] > -Infinity) ids.push(id);
  }
  // The released safe_logits mask also leaves the shared rest token available.
  if (allowRest && logits[REST] > -Infinity) ids.push(REST);
  if (ids.length < 2) return () => ids[0] ?? fallback;

  const score = (id: number) => logits[id] === Infinity ? 10_000 : logits[id] / 0.9;
  ids.sort((a, b) => score(b) - score(a));
  const peak = score(ids[0]);
  const mass = new Float64Array(ids.length);
  let total = 0;
  for (let i = 0; i < ids.length; i++) {
    total += Math.exp(score(ids[i]) - peak);
    mass[i] = total;
  }
  let last = 0;
  while (last + 1 < ids.length && mass[last] <= total * 0.95) last++;
  return () => {
    const draw = random() * mass[last];
    let i = 0;
    while (i < last && mass[i] <= draw) i++;
    return ids[i];
  };
}

async function nextEvent(
  history: AmtEvent[], endTick: number, plan: ResponsePlan, accepted: number[],
  onsetPitches: Set<number>, instruments: Set<number>, predict: Predict, checkActive: () => void,
  random: () => number, responseRole?: number,
): Promise<AmtEvent | undefined> {
  const current = history[history.length - 1].tick;
  let first = Math.max(0, history.length - HISTORY_EVENTS);
  // Leave the response inside the model's 100-second time vocabulary even
  // when the visitor has held a long note or entered an unusually long call.
  while (first < history.length - 1 && endTick - history[first].tick >= DUR) first++;
  const offset = history[first].tick;
  const prefix = [AUTOREGRESS];
  for (let i = first; i < history.length; i++) {
    const e = history[i];
    prefix.push(e.tick - offset, DUR + e.durationTicks, NOTE + e.instrument * PITCHES + e.midi);
  }
  const allowedInstruments = instruments.size >= 15 ? instruments : undefined;
  const cache = new Map<string, () => number>();
  const draw = async (suffix: number[], low: number, high: number, fallback: number) => {
    checkActive();
    const key = low + ":" + suffix.join(",");
    let choose = cache.get(key);
    if (!choose) {
      const logits = await predict([...prefix, ...suffix]);
      checkActive();
      const pitchSlot = suffix.length === 2;
      choose = sampler(logits, low, high, fallback, random, pitchSlot ? allowedInstruments : undefined,
        !pitchSlot || responseRole === undefined, pitchSlot ? plan : undefined);
      cache.set(key, choose);
    }
    return choose();
  };

  let retryLater = false;
  for (let attempt = 1; attempt <= 8; attempt++) {
    // A reply starts after the prompt. Within the reply, AMT encodes each
    // distinct pitch in a chord as another event at the very same tick.
    const earliest = current - offset + Number(!accepted.length || (attempt === 8 && retryLater));
    const time = await draw([], earliest, DUR, endTick - offset);
    if (time + offset >= endTick) return;
    const duration = await draw([time], DUR, NOTE, DUR + 25);
    const firstPitch = NOTE + (responseRole ?? 0) * PITCHES;
    const note = await draw([time, duration], firstPitch, responseRole === undefined ? REST : firstPitch + PITCHES, REST);
    if (note === REST) return;
    const encoded = note - NOTE;
    const candidate: AmtEvent = {
      tick: time + offset,
      // Preserve the duration vocabulary ceiling for malformed/rest-in-duration output.
      durationTicks: clamp(duration - DUR, 1, NOTE - DUR - 1),
      midi: encoded % PITCHES,
      instrument: clamp(Math.floor(encoded / PITCHES), 0, 127),
    };
    if (candidate.tick === current) {
      if (!onsetPitches.has(candidate.midi)) return candidate;
      retryLater = true;
      continue;
    }
    // Keep a persistent model-selected pitch intact (e.g. a repeated bass)
    // instead of rewriting a voice and feeding the invented interval back.
    if (!plan.polyphonic && attempt < 8 && rejectedPitch(candidate.midi, accepted)) continue;
    return candidate;
  }
}

function emitRescue(prompt: ScheduledNote[], plan: ResponsePlan, emit: (note: ScheduledNote) => void) {
  const source = prompt.slice(-plan.noteCount);
  const start = source[0].start;
  const end = source.reduce((latest, n) => Math.max(latest, n.start + n.duration), start);
  const scale = Math.max(0.2, plan.seconds / Math.max(0.001, end - start));
  const accepted: number[] = [];
  for (const note of source) {
    let midi = clamp(2 * plan.center - note.midi + (plan.descending ? -5 : 5), plan.minPitch, plan.maxPitch);
    if (rejectedPitch(midi, accepted)) midi = repairPitch(midi, accepted, plan);
    accepted.push(midi);
    emit({
      midi, velocity: note.velocity, start: roundEven((note.start - start) * scale * TICKS) / TICKS,
      duration: clamp(roundEven(note.duration * scale * TICKS), 4, 250) / TICKS,
    });
  }
}

export async function generatePhrase(
  notes: CapturedNote[], predict: Predict, emit: (note: ScheduledNote) => void, cancelled: () => boolean,
  random = Math.random, responseRole?: number,
): Promise<EngineName> {
  const checkActive = () => {
    if (cancelled()) throw new DOMException("本次接句已取消。", "AbortError");
  };
  checkActive();
  const { plan, prompt } = prepareCall(notes);
  const history: AmtEvent[] = prompt.map(note => ({
    tick: roundEven(note.start * TICKS), durationTicks: clamp(roundEven(note.duration * TICKS), 1, NOTE - DUR - 1),
    midi: note.midi, instrument: 0,
  }));
  // The research stream measures response timing from the final retained onset.
  const origin = history[history.length - 1].tick;
  const end = origin + roundEven(plan.seconds * TICKS);
  const instruments = new Set([0]);
  const accepted: number[] = [];
  const onsetPitches = new Set<number>();
  let endTick = end;
  while (accepted.length < MAX_EVENTS) {
    const event = await nextEvent(history, endTick, plan, accepted, onsetPitches, instruments, predict, checkActive, random, responseRole);
    checkActive();
    if (!event) break;
    if (event.tick !== history[history.length - 1].tick) onsetPitches.clear();
    onsetPitches.add(event.midi);
    accepted.push(event.midi);
    instruments.add(event.instrument);
    history.push(event);
    const start = (event.tick - origin) / TICKS;
    emit({ midi: event.midi, velocity: 92, start, duration: event.durationTicks / TICKS });
    // Let AMT finish the voicing at the last onset before closing the phrase.
    if (accepted.length >= plan.noteCount && start >= plan.seconds * 0.8) endTick = event.tick + 1;
  }
  checkActive();
  if (accepted.length) return "controlled_amt";
  emitRescue(prompt, plan, note => { checkActive(); emit(note); });
  return "motif_fallback";
}
