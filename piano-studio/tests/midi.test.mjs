import test from "node:test";
import assert from "node:assert/strict";
import { encodeMidi } from "../lib/midi.mjs";

// Independent reader for explicit-status SMF events, including the final
// note-off and pedal state on every channel. No synthesizer is involved.
function parse(source) {
  assert.ok(source instanceof Uint8Array);
  const buf = Buffer.from(source);
  let i = 0;
  function read(n) { const x = buf.readUIntBE(i,n); i += n; return x; }
  function text(n) { const s = buf.toString("ascii", i, i+n); i += n; return s; }
  function vlq() {
    let value = 0;
    for (let k = 0; k < 4; k++) {
      const byte = read(1);
      value = value * 128 + (byte & 127);
      if (byte < 128) return value;
    }
    assert.fail("Invalid delta");
  }
  assert.equal(text(4), "MThd");
  assert.equal(read(4), 6);
  assert.equal(read(2), 1);
  assert.equal(read(2), 3);
  const resolution = read(2);
  assert.ok(resolution > 0 && resolution < 32768);
  let tempo;
  const tracks = [];
  for (let j = 0; j < 3; j++) {
    assert.equal(text(4), "MTrk");
    const end = read(4) + i;
    const active = new Map(), pedal = new Set();
    let time = 0;
    const ms = () => Math.round(time * tempo / resolution / 1000);
    const tr = {notes:[],cc:[]};
    tracks.push(tr);
    while (i < end) {
      time += vlq();
      const status = read(1);
      if (status === 255) {
        const meta = read(1), len = vlq();
        if (meta === 3) tr.name = text(len);
        else if (meta === 81) {
          assert.equal(j, 0);
          assert.equal(time, 0);
          assert.equal(len, 3);
          tempo = read(len);
        } else {
          assert.equal(meta, 47);
          assert.equal(len, 0);
          assert.equal(i, end);
          tr.end = ms();
        }
        continue;
      }
      const type = status >> 4, ch = status & 15, p = read(1), v = read(1);
      assert.ok(p < 128 && v < 128 && ch !== 9);
      const key = ch * 128 + p;
      if (type === 9) {
        assert.ok(v > 0 && !active.has(key));
        const n = {p, v, ch, t: ms()};
        active.set(key,n);
        tr.notes.push(n);
      } else if (type === 8) {
        assert.ok(active.has(key));
        const n = active.get(key);
        n.d = ms() - n.t;
        assert.ok(n.d > 0);
        active.delete(key);
      } else {
        assert.equal(type, 11);
        assert.equal(p, 64);
        assert.ok(v === 0 || v === 127);
        tr.cc.push([ms(),ch,v]);
        if (v) pedal.add(ch); else pedal.delete(ch);
      }
    }
    assert.equal(i, end);
    assert.ok(Number.isInteger(tr.end));
    assert.equal(active.size, 0);
    assert.equal(pedal.size, 0);
  }
  assert.equal(i, buf.length);
  assert.deepEqual(tracks.map(tr => tr.name), ["Tempo","You","AI"]);
  assert.ok(tracks.every(tr => tr.end === tracks[0].end));
  return {tempo, tracks};
}

const n = {p:60,v:100,t:0,d:1,ai:false};

test("recovers timings and velocities at tempo limits, with long gaps", () => {
  for (const bpm of [40, 112.25, 220]) {
    const notes = [{...n,p:127,v:1,ai:true,t:1799999}, {...n,p:0,v:127,t:717,d:17}];
    const pedals = [{t:1501,down:false},{t:717,down:true}];
    const take = {notes,pedals,bpm};
    const before = structuredClone(take);
    const {tempo,tracks} = parse(encodeMidi(take));
    assert.deepEqual(take,before);
    assert.equal(tempo,Math.round(60000000/bpm));
    assert.equal(tracks[0].end,1800000);
    assert.deepEqual(tracks[1].notes,[{p:0,v:127,ch:0,t:717,d:17}]);
    assert.deepEqual(tracks[2].notes,[{p:127,v:1,ch:1,t:1799999,d:1}]);
    assert.deepEqual(tracks[1].cc,[[717,0,127],[1501,0,0]]);
    assert.deepEqual(tracks[2].cc,[]);
  }
});

test("separates overlapping unisons, reuses released keys and lifts a held pedal", () => {
  const notes = [{...n,d:75}, {...n,t:3,d:7}, {...n,t:10,d:82}, {...n,t:2,d:4,ai:true}];
  const {tracks} = parse(encodeMidi({bpm:105,notes,pedals:[{t:1,down:true}]}));
  assert.deepEqual(tracks[1].notes.map(m=>[m.ch,m.t,m.d]),[[0,0,75],[2,3,7],[2,10,82]]);
  assert.deepEqual(tracks[1].cc,[[1,0,127],[1,2,127],[92,0,0],[92,2,0]]);
  assert.equal(tracks[2].notes[0].ch,1);
  assert.deepEqual(tracks[2].cc,[]);
});

test("bounded playback with saturated channels, no hanging notes", () => {
  const notes = Array.from({length:20000},(_,i)=>({...n, t:Math.floor(i/24),d:20,ai:i%2===0}));
  const {tracks} = parse(encodeMidi({bpm:110, notes}));
  assert.equal(tracks[2].end,853);
  assert.ok(tracks[2].notes.length>0);
});

test("rejects invalid byte data, time bounds and excessive input", () => {
  for (const patch of [{bpm:0},{bpm:221},{pedals:[{t:10,down:1}]},{notes:Array(20001).fill(n)},
    ...[{p:-1},{p:128},{d:0},{v:0},{v:128},{t:-1},{t:1800000},{ai:"false"}].map(change=>({notes:[{...n,...change}]}))]){
    assert.throws(()=>encodeMidi({bpm:112,notes:[n],...patch}),RangeError);
  }
});
