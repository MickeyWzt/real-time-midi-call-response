// Standard MIDI File, format 1. The recordings use absolute milliseconds.
// At 40 BPM a tick is still shorter than a millisecond.
const PPQN = 1920;
const MAX_MS = 30 * 60 * 1000;
const YOU = [0, 2, 4, 6, 8, 10, 12, 14];
const AI = [1, 3, 5, 7, 11, 13, 15]; // skip the GM percussion channel

function check(ok) {
  if (!ok) throw new RangeError("Invalid MIDI take");
}
function integer(n, min, max) {
  return Number.isInteger(n) && n >= min && n <= max;
}

function delta(bytes, ticks) {
  // SMF variable-length quantity, at most four bytes within the take limits.
  if (ticks >= 1 << 21) bytes.push(128 | ((ticks >>> 21) & 127));
  if (ticks >= 1 << 14) bytes.push(128 | ((ticks >>> 14) & 127));
  if (ticks >= 1 << 7) bytes.push(128 | ((ticks >>> 7) & 127));
  bytes.push(ticks & 127);
}

function track(name, events, end, channels, tempo) {
  const out = [77, 84, 114, 107, 0, 0, 0, 0, 0, 255, 3, name.length];
  for (const c of name) out.push(c.charCodeAt(0));
  if (tempo) out.push(0, 255, 81, 3, tempo >>> 16, (tempo >>> 8) & 255, tempo & 255);
  // At a shared timestamp send pedal changes, then releases, then attacks.
  events.sort((a, b) => a.at - b.at || a.order - b.order);
  let last = 0;
  for (const event of events) {
    delta(out, event.at - last);
    last = event.at;
    if (event.order === 0) {
      for (const ch of channels) {
        if (ch !== channels[0]) out.push(0);
        out.push(0xb0 | ch, 64, event.down ? 127 : 0);
      }
    } else {
      out.push(event.status, event.p, event.v);
    }
  }
  delta(out, end - last);
  out.push(255, 47, 0);
  const n = out.length - 8;
  out[4] = n >>> 24;
  out[5] = (n >>> 16) & 255;
  out[6] = (n >>> 8) & 255;
  out[7] = n & 255;
  return Uint8Array.from(out);
}

function part(name, notes, pedals, pool, tick, end) {
  const events = [];
  const byPitch = new Map();
  let used = 1;
  for (const {p, v, t, d} of notes) {
    const at = tick(t);
    const until = tick(t + d);
    // Repeated keys on one channel have ambiguous note-offs. Allocate a
    // separate channel for each simultaneous instance of the same pitch.
    const slots = byPitch.get(p) ?? [];
    byPitch.set(p, slots);
    let slot = slots.findIndex(off => off.at <= at);
    if (slot < 0 && slots.length < pool.length) slot = slots.length;
    if (slot < 0) {
      // In pathological unisons, steal the oldest voice. If every slot was
      // just attacked, coalesce the duplicate while keeping the longer tail.
      slot = slots.reduce((oldest, off, i) => off.start < slots[oldest].start ? i : oldest, 0);
      if (slots[slot].start === at) {
        slots[slot].at = Math.max(slots[slot].at, until);
        continue;
      }
      slots[slot].at = at;
    }
    used = Math.max(used, slot + 1);
    const ch = pool[slot];
    const off = {at: until, start: at, order: 1, status: 0x80 | ch, p, v: 0};
    slots[slot] = off;
    events.push({at, order: 2, status: 0x90 | ch, p, v}, off);
  }
  for (const {t, down} of pedals) events.push({at: tick(t), order: 0, down});
  if (pedals.at(-1)?.down) events.push({at: end, order: 0, down: false});
  return track(name, events, end, pool.slice(0, used));
}

export function encodeMidi(take) {
  const {bpm, notes, pedals = []} = take ?? {};
  check(Number.isFinite(bpm) && bpm >= 40 && bpm <= 220);
  check(Array.isArray(notes) && notes.length <= 20000);
  check(Array.isArray(pedals) && pedals.length <= 20000);
  let ms = 0;
  for (const n of notes) {
    check(n && integer(n.p, 0, 127) && integer(n.v, 1, 127) &&
      integer(n.t, 0, MAX_MS) && integer(n.d, 1, MAX_MS - n.t) && typeof n.ai === "boolean");
    ms = Math.max(ms, n.t + n.d);
  }
  for (const c of pedals) {
    check(c && integer(c.t, 0, MAX_MS) && typeof c.down === "boolean");
    ms = Math.max(ms, c.t);
  }
  const tempo = Math.round(60000000 / bpm);
  const tick = t => Math.round(t * 1000 * PPQN / tempo);
  const end = tick(ms);
  const sorted = notes.slice().sort((a, b) => a.t - b.t);
  const pedal = pedals.slice().sort((a, b) => a.t - b.t);
  const header = Uint8Array.of(77, 84, 104, 100, 0, 0, 0, 6, 0, 1, 0, 3, PPQN >> 8, PPQN & 255);
  const pieces = [
    header, track("Tempo", [], end, [], tempo),
    part("You", sorted.filter(n => !n.ai), pedal, YOU, tick, end),
    part("AI", sorted.filter(n => n.ai), [], AI, tick, end)
  ];
  const result = new Uint8Array(pieces.reduce((sum, a) => sum + a.length, 0));
  let position = 0;
  for (const piece of pieces) {
    result.set(piece, position);
    position += piece.length;
  }
  return result;
}
