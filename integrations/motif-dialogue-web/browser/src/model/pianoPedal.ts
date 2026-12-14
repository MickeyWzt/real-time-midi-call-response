import type { ScheduledNote } from "../domain/types";
import layers from "./pianoPedal.json";

export const maxPedalMs = 360;

function event(n: ScheduledNote) {
  return { t: Math.round(100 * n.start), d: Math.round(100 * n.duration), p: n.midi };
}

// Estimate the time between physical key release and damper return. Only
// attacks that have already sounded can influence the release envelope.
export function pedalMs(note: ScheduledNote, played: ScheduledNote[]) {
  const { t, d, p } = event(note);
  const end = t + d;
  const history = played.map(event).filter(n => n.t <= end);
  const local = history.filter(n => n.t >= end - 100);
  const active = history.filter(n => n.t + n.d > end);
  const near = local.filter(n => end - n.t <= 20);
  const pitches = active.map(n => n.p);
  const cluster = history.filter(n => Math.abs(n.t - t) <= 4).map(n => n.p);
  const low = (xs: number[]) => xs.length ? (p - Math.min(...xs)) / 24 : 0;
  const high = (xs: number[]) => xs.length ? (Math.max(...xs) - p) / 24 : 0;
  let input = [
    (p - 60) / 24, (note.velocity - 70) / 32, Math.log1p(d) / 4, Math.min(2, d / 50),
    Math.min(10, active.length) / 5, Math.min(22, local.length) / 12, Math.min(12, near.length) / 5,
    Math.min(7, cluster.length) / 3, low(pitches), high(pitches), low(cluster), high(cluster),
    Math.min(60, ...local.map(n => end - n.t)) / 50,
    local.filter(n => n.p === p).length / 3, near.filter(n => n.p < 50).length / 3,
    local.filter(n => n.t + n.d === end).length / 4,
  ];
  for (const [index, layer] of layers.entries()) {
    input = layer.weight.map((row, i) => {
      const z = row.reduce((sum, weight, k) => sum + weight * input[k], layer.bias[i]);
      return index === layers.length - 1 ? 1 / (1 + Math.exp(-z)) : z / (1 + Math.exp(-z));
    });
  }
  return maxPedalMs * input[0];
}
