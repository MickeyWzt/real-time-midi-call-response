import { expect, it } from "vitest";
import { sampleRegionFor, splitLayer } from "../audio/sampleMap";
import { pedalMs } from "./pianoPedal";
import { slotRows } from "./slotRows";
import { singleLine } from "./texture";

it("recognizes legato lines and protects held basses, small chords and rolls", () => {
  const line = [60,62,64].map((midi,i) => ({ midi, start:.2*i, end:.2*i+.24, velocity:70 }));
  expect(singleLine(line)).toBe(true);
  expect(singleLine(line.slice(0,2))).toBe(false);
  expect(singleLine([{...line[0],end:1},...line.slice(1)])).toBe(false);
  expect(singleLine([...line,{...line[0],midi:48,start:.025}])).toBe(false);
});

it("restricts the output projection to legal slot rows and preserves REST", () => {
  const rest = 11_000 + 129 * 128;
  const ids = (rows: Int32Array) => [rows[0], rows.at(-2), rows.at(-1), rows.length];
  expect(ids(slotRows(10, 1))).toEqual([0, 9999, rest, 10001]);
  expect(ids(slotRows(11, 1))).toEqual([10000, 10999, rest, 1001]);
  expect(ids(slotRows(12))).toEqual([11000, rest - 1, rest, rest - 11000 + 1]);
  expect(ids(slotRows(12, 0))).toEqual([11000, 11127, rest, 129]);
  expect(ids(slotRows(12, 1))).toEqual([11128, 11255, rest, 129]);
  expect([...slotRows(32, 1, true)]).toEqual([rest]);
});

it("matches the Python pedal model at key-off and ignores future notes", () => {
  const first = {midi:60, start:0, duration:.20, velocity:86};
  const notes = [first,{...first, midi:64, duration:.35},{...first, midi:67, duration:.5}];
  const ms = pedalMs(first, notes);
  expect(ms).toBeCloseTo(286.563, 2);
  expect(pedalMs(first, [...notes,{...first,start:.21}])).toBe(ms);
});

it("covers all 88 keys with three velocity layers and rejects truncated packs", () => {
  for (let midi = 21; midi <= 108; midi++) {
    const region = sampleRegionFor(midi,80);
    expect(Math.abs(region.anchorMidi - midi)).toBeLessThanOrEqual(1);
    expect([30,72,100].map(v => sampleRegionFor(midi, v).layer)).toEqual([4,9,13]);
  }
  const data = new ArrayBuffer(150);
  const header = new DataView(data);
  for (let i=0; i < 30; i++) header.setUint32(i*4,1,true);
  expect(splitLayer(data).size).toBe(30);
  expect(splitLayer(data).get(108)?.byteLength).toBe(1);
  expect(() => splitLayer(data.slice(0,149))).toThrow("采样不完整");
});
