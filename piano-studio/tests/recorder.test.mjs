import test from 'node:test';
import assert from 'node:assert/strict';
import {Recorder} from '../instrument/live-ui/recorder.mjs';
test('the full session survives a cropped roll, pedal, interruptions, repeated stop and empty restarts',()=>{
  let now=100, draft, saved=0;
  const r=new Recorder(()=>({bpm:112}),t=>{draft=t;saved++},()=>now);
  r.arm();r.pedal(true);const release=r.start(60,90,false);
  now+=250;release();now+=30;r.pedal(false);
  now+=60000;const off=r.start(60,80,true);
  now+=200;off(180);now+=50;off(0,true);
  now+=220;r.start(60,75,false);now+=300;r.stop();r.stop();r.arm();r.stop();
  assert.equal(saved,1);assert.deepEqual(draft.notes.map(n=>[n.t,n.d,n.ai]),[[0,250,false],[60280,250,true],[60750,300,false]]);
  assert.deepEqual(draft.pedals,[{t:0,down:true},{t:280,down:false}]);
});
