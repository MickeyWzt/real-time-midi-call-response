import type { ScheduledNote } from "../domain/types";
import layers from "./pianoTouch.json";

interface Attack {
  tick: number;
  durationTicks: number;
  midi: number;
}

function mean(values: number[]) {
  return values.reduce((total, value) => total + value, 0) / values.length;
}

// Same features as piano_voicing.py. The next group's time is known once the
// attack buffer closes. No future pitches or response velocities are used.
export function pianoTouch(call: ScheduledNote[]) {
  const velocities = call.map(note => note.velocity);
  const pitches = call.map(note => note.midi);
  const level = mean(velocities);
  const center = mean(pitches);
  const deviation = Math.sqrt(mean(velocities.map(v => (v - level) ** 2)));
  const delta = (values: number[]) => values.length ? (mean(values) - level) / 16 : 0;
  const span = call.reduce((end, note) => Math.max(end, Math.round(note.start * 100)
    + Math.max(1, Math.round(note.duration * 100))), 1);
  const context = [
    (level - 75) / 30, deviation / 18,
    delta(call.filter(n => n.midi < center).map(n => n.velocity)),
    delta(call.filter(n => n.midi >= center).map(n => n.velocity)),
    delta(velocities.slice(-6)), (center - 60) / 18,
    (Math.max(...pitches) - Math.min(...pitches)) / 32, Math.min(2, 10 * call.length / span),
  ];
  const history: Attack[] = [];
  return (note: Attack, group: Attack[], nextTick?: number) => {
    const { tick, midi, durationTicks } = note;
    const previous = history.at(-1);
    const elapsed = previous ? tick - previous.tick : 0;
    const movement = previous ? midi - previous.midi : 0;
    const active = history.filter(n => n.tick + n.durationTicks > tick).map(n => n.midi);
    const near = call.filter(n => Math.abs(n.midi - midi) <= 3).map(n => n.velocity);
    const first = group[0].tick;
    const chord = group.map(n => n.midi);
    const low = Math.min(...chord), high = Math.max(...chord);
    const gap = nextTick === undefined ? 90 : nextTick - first;
    const prior = history.filter(n => n.tick < first && n.tick >= first - 110).map(n => n.midi);
    const echo = call.filter(n => Math.abs(Math.round(n.start*100) - tick) <= 6 && Math.abs(n.midi - midi) <= 1);
    const local = call.filter(n => Math.abs(Math.round(n.start*100) - first) <= 40);
    let input = [
      ...context, (midi - 60) / 20, (midi - center) / 12, delta(near),
      Math.min(2, durationTicks / 50), Math.log1p(durationTicks) / 4,
      Math.min(2, elapsed / 50), movement / 14, Math.abs(movement) / 14, Number(!previous),
      Math.min(active.length, 8) / 4, Math.min(history.filter(n => n.tick >= tick - 4).length, 6) / 3,
      active.length ? (midi - Math.min(...active)) / 16 : 0,
      active.length ? (midi - Math.max(...active)) / 16 : 0,
      Number(previous?.midi === midi), Math.min(1.5, tick / span),
      Math.min(1, history.filter(n => n.tick >= tick - 50).length / 10),
      Math.min(8, chord.length)/4, Number(midi === high), Number(midi === low), (midi-low)/20, (high-midi)/20,
      (midi-mean(chord))/16, (tick-first)/5, Math.min(gap/60,2), Math.log1p(gap)/4,
      Math.min(durationTicks/Math.max(1,gap),2), durationTicks/Math.max(...group.map(n => n.durationTicks)),
      Number(nextTick === undefined),
      prior.length ? (midi-Math.max(...prior))/16 : 0, prior.length ? (midi-Math.min(...prior))/16 : 0,
      Math.min(1,Math.max(-1,(span-tick)/100)), Number(!!echo.length),
      delta(echo.map(n => n.velocity)), delta(local.map(n => n.velocity)),
    ];
    history.push(note);
    for (const [index, layer] of layers.entries()) {
      input = layer.weight.map((row, i) => {
        const z = row.reduce((sum, weight, k) => sum + weight * input[k], layer.bias[i]);
        return index === layers.length - 1 ? z : z / (1 + Math.exp(-z));
      });
    }
    return Math.max(1, Math.min(127, Math.round(level + input[0] * 16)));
  };
}
