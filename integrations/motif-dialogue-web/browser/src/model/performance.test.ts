import { expect, it } from "vitest";
import { sampleRegionFor, splitLayer } from "../audio/sampleMap";
import { pedalMs } from "./pianoPedal";
import { slotRows } from "./slotRows";
import { singleLine } from "./texture";
import { pianoTouch } from "./pianoTouch";
import { liveVariants, replyVariant, variants } from "./variants";
import { promptTokens } from "./phraseDecoder";

it("matches the frozen Python touch network on a rolled chord and its following note", () => {
  const call = [[0,45,48,64],[0,45,52,71],[0,45,72,93],[52,28,69,86]]
    .map(([t,d,midi,velocity]) => ({midi,start:t/100,duration:d/100,velocity}));
  const touch = pianoTouch(call);
  const attack = [[0,39,48],[0,45,55],[3,23,72]].map(([tick,durationTicks,midi])=>({tick,durationTicks,midi}));
  const final = {tick:28,durationTicks:24,midi:74};
  expect(attack.map(note=>touch(note,attack,28))).toEqual([65,70,95]);
  expect(touch(final,[final])).toBe(94);
});

it("routes 特调版 to its own two rows without changing the V9 player", () => {
  expect(variants).not.toHaveProperty("peer");
  expect(liveVariants.peer.label).toBe("特调版");
  const short = [{start:1.1,end:1.5}, {start:0,end:3.994}];
  const long = [...short, {start:1.5,end:3.996}];
  expect(replyVariant("peer",short)).toMatchObject({index:4, role:1});
  expect(replyVariant("peer",long)).toMatchObject({index:5, role:1});
  expect(replyVariant("crd",short).index).toBe(2);
  expect(replyVariant("crd",long).index).toBe(3);
});

it("routes complete long CRD calls consistently while retaining original and jazz", () => {
  const notes = [{start:15,end:19.003},{start:15.04,end:15.16}];
  expect(replyVariant("crd",notes)).toMatchObject({role:1,index:3});
  expect(replyVariant("crd",notes.slice(1)).index).toBe(2);
  expect(replyVariant("original",notes).index).toBe(0);
  expect(replyVariant("jazz",notes)).toMatchObject({role:0,index:1});
});

it("warms only representable, sorted prefixes with performed durations", () => {
  const notes = [64,60].map(midi=>({midi,start:10,end:10.5,velocity:85}));
  expect(promptTokens(notes)).toEqual([55026,0,10050,11060,0,10050,11064]);
  expect(promptTokens([...notes,{...notes[0],start:120,end:121}])).toEqual([]);
});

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
