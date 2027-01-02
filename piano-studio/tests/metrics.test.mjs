import {test} from 'node:test';
import assert from 'node:assert/strict';
import {reporter, modelEvents} from '../instrument/live-ui/metrics.mjs';

const choice='md-analytics-v1', visitor='md-visitor-v1';
function fixture(){
  const sent=[], store=new Map();
  const browser={
    navigator:{},
    crypto:globalThis.crypto,
    localStorage:{
      getItem:key=>store.get(key)??null,
      setItem:(key,value)=>store.set(key,value),
    },
    async fetch(url,options){sent.push({url,...options,body:JSON.parse(options.body)})},
  };
  return {browser,store,sent,names:()=>sent.map(item=>item.body.event)};
}

test('no consent, no browser ID and no retrospective activity',()=>{
  const {browser,store,sent,names}=fixture();
  const metrics=reporter(true,browser);
  assert.equal(metrics.refresh(),null);
  assert.equal(metrics.event('play'),false);
  assert.equal(store.size,0);
  assert.equal(sent.length,0);
  store.set(choice,'yes');
  metrics.refresh();
  assert.deepEqual(names(),['visit','studio']);
  const id=store.get(visitor);
  assert.match(id,/^[a-f0-9-]{36}$/);
  for(const name of ['play','play','attempt','reply','reply','unknown','played A5'])metrics.event(name);
  assert.deepEqual(names(),['visit','studio','play','attempt','reply']);
  for(const req of sent){
    assert.equal(req.url,'/api/metrics');
    assert.equal(req.method,'POST');
    assert.equal(req.credentials,'omit');
    assert.equal(req.referrerPolicy,'origin');
    assert.equal(req.redirect,'error');
    assert.deepEqual(req.body,{visitor:id,event:req.body.event});
  }
  store.set(choice,'no');
  store.delete(visitor);
  assert.equal(metrics.event('ready'),false);
  metrics.refresh();
  assert.equal(metrics.event('error'),false);
  assert.equal(sent.length,5);
  assert(!store.has(visitor));
});

test('privacy signals and inaccessible storage disable reports',()=>{
  for(const signal of [{doNotTrack:'1'},{globalPrivacyControl:true},{}]){
    const {browser,store,sent}=fixture();
    store.set(choice,'yes');
    browser.navigator=signal;
    if(!Object.keys(signal).length)Object.defineProperty(browser,'localStorage',{get(){throw Error('blocked')}});
    const metrics=reporter(false,browser);
    assert.equal(metrics.refresh(),'no');
    assert.equal(metrics.event('visit'),false);
    assert.equal(sent.length,0);
    assert(!store.has(visitor));
  }
});

test('home and studio reuse a random ID, never a malformed local ID, and deduplicate per page per UTC day',t=>{
  const {browser,store,names,sent}=fixture();
  t.mock.timers.enable({apis:['Date'],now:Date.UTC(2026,11,30,23,59,59)});
  store.set(choice,'yes');
  store.set(visitor,'someone@example.org');
  const home=reporter(false,browser);
  home.refresh();home.refresh();
  const studio=reporter(true,browser);
  studio.refresh();studio.event('play');
  t.mock.timers.tick(1000);
  studio.event('play');studio.event('play');
  assert.deepEqual(names(),['visit','visit','studio','play','visit','studio','play']);
  assert.notEqual(store.get(visitor),'someone@example.org');
  assert(sent.every(item=>item.body.visitor===store.get(visitor)));
});

test('cache hits and local models count as ready, not downloads',()=>{
  const names=[];
  const state=modelEvents(name=>names.push(name),10);
  state({phase:'idle',bytes:10});
  state({phase:'downloading',bytes:10});
  state({phase:'idle',bytes:10});
  state({phase:'loading',bytes:10});
  state({phase:'ready',bytes:10});
  state({phase:'loading',bytes:0});
  state({phase:'ready',bytes:0});
  assert.deepEqual(names,['ready','ready']);
});

test('track download progress transitions and genuine errors, without backfilling starts',()=>{
  const names=[];
  let consent=false;
  const state=modelEvents(name=>consent&&names.push(name),10);
  state({phase:'downloading',bytes:1});
  consent=true;
  state({phase:'downloading',bytes:10});
  state({phase:'idle',bytes:10});
  assert.deepEqual(names,[]);
  state({phase:'downloading',bytes:0});
  state({phase:'downloading',bytes:4});
  state({phase:'idle',bytes:4});
  state({phase:'downloading',bytes:4});
  state({phase:'downloading',bytes:10});
  state({phase:'idle',bytes:10});
  state({phase:'loading',bytes:10});
  state({phase:'error',bytes:10});
  assert.deepEqual(names,['download','download','complete','error']);
});
