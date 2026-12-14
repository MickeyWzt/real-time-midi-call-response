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

// The model predicts a residual above or below the player's own mean strike.
// Only the call and earlier generated notes are available when a note is emitted.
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
  return (note: Attack) => {
    const { tick, midi, durationTicks } = note;
    const previous = history.at(-1);
    const elapsed = previous ? tick - previous.tick : 0;
    const movement = previous ? midi - previous.midi : 0;
    const active = history.filter(n => n.tick + n.durationTicks > tick).map(n => n.midi);
    const near = call.filter(n => Math.abs(n.midi - midi) <= 3).map(n => n.velocity);
    let input = [
      ...context, (midi - 60) / 20, (midi - center) / 12, delta(near),
      Math.min(2, durationTicks / 50), Math.log1p(durationTicks) / 4,
      Math.min(2, elapsed / 50), movement / 14, Math.abs(movement) / 14, Number(!previous),
      Math.min(active.length, 8) / 4, Math.min(history.filter(n => n.tick >= tick - 4).length, 6) / 3,
      active.length ? (midi - Math.min(...active)) / 16 : 0,
      active.length ? (midi - Math.max(...active)) / 16 : 0,
      Number(previous?.midi === midi), Math.min(1.5, tick / span),
      Math.min(1, history.filter(n => n.tick >= tick - 50).length / 10),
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
