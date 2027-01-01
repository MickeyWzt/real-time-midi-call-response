import test from 'node:test';
import assert from 'node:assert/strict';
import {setImmediate as settle} from 'node:timers/promises';
import {createLibrary} from '../instrument/live-ui/library.js';

const key='music-dialogue-draft-v1';
const guest={signedIn:false,providers:['google']};
const owner={...guest,signedIn:true,scope:'one',profile:{alias:'Player'}};
const take={bpm:120,variant:'peer',notes:[{t:0,d:100,p:60,v:64,ai:false}],pedals:[]};

// Exercise the actual dialog handlers with a tab-local cache and no network.
async function studio(t,initial=owner){
  const storage=new Map(),posts=[];
  const state={session:initial,postStatus:201,listOffline:false};
  const globals={
    window:{addEventListener(){}},location:{search:''},history:{replaceState(){}},
    sessionStorage:{getItem:k=>storage.get(k)??null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},
    document:{addEventListener(){},getElementById:id=>elements[id]},
    fetch:async(path,{method,body})=>{
      if(path==='/api/session')return Response.json(state.session);
      assert.equal(path,'/api/works');
      if(method==='POST'){
        posts.push(JSON.parse(body));
        return Response.json(state.postStatus===201?{id:posts.at(-1).id}:{error:'Please sign in again.'},{status:state.postStatus});
      }
      if(state.listOffline)throw new TypeError('Offline');
      return Response.json({works:[],limit:100});
    },
  };
  let elements,library;
  for(const [name,value] of Object.entries(globals)){
    const old=Object.getOwnPropertyDescriptor(globalThis,name);
    Object.defineProperty(globalThis,name,{value,configurable:true});
    t.after(()=>{if(old)Object.defineProperty(globalThis,name,old);else delete globalThis[name]});
  }
  async function load(search=''){
    globals.location.search=search;
    elements={
      library:{addEventListener(){},setAttribute(){},removeAttribute(){},showModal(){this.open=true},close(){this.open=false}},
      account:{firstElementChild:{},setAttribute(){}},'save-take':{classList:{add(){},remove(){}}},
      'open-library':{},'close-library':{},'library-heading':{},'library-content':{},'lib-error':{},
      'md-name':{focus(){},value:'First take'},
    };
    library=createLibrary({stop(){},toast(){}});
    await settle();
  }
  await load();
  const body=()=>elements['library-content'];
  return {
    state,posts,load,storage,record:()=>library.captured(take),
    draft:()=>JSON.parse(storage.get(key)??'null'),
    save:()=>elements['save-take'].onclick(),
    html:()=>body().innerHTML,heading:()=>elements['library-heading'].textContent,
    submit:async()=>{body().onsubmit({preventDefault(){}});await settle()},
    click:async action=>{
      assert.match(body().innerHTML,new RegExp('data-action="'+action+'"'));
      body().onclick({target:{closest:()=>({hasAttribute:()=>false,dataset:{action}})}});
      await settle();
    },
  };
}

test('expiry locks the take until its owner returns, including across a sign-in redirect',async t=>{
  const s=await studio(t);
  s.record();
  const original=s.draft();
  s.state.session=guest;
  await s.save();
  assert.deepEqual(s.draft(),original);
  assert.doesNotMatch(s.html(),/Download MIDI|Save privately/);
  assert.match(s.html(),/same account/i);
  s.storage.set('md-intent','save');
  s.state.session=owner;
  await s.load('?resume=1');
  assert.match(s.html(),/Download MIDI/);
  assert.equal(s.posts.length,0);
  await s.submit();
  assert.deepEqual(s.posts,[{id:original.id,title:'First take',take}]);
  assert.equal(s.draft(),null);
});

test('a different account cannot see or upload a pending take',async t=>{
  const s=await studio(t);
  s.record();
  s.state.session=guest;
  await s.save();
  s.state.session={...owner,scope:'two'};
  await s.load('?open=save');
  assert.equal(s.draft(),null);
  assert.doesNotMatch(s.html(),/Download MIDI|Save privately|Unsaved take/);
  assert.equal(s.posts.length,0);
});

test('a guest can still download locally',async t=>{
  const s=await studio(t,guest);
  s.record();
  await s.save();
  assert.match(s.html(),/Download MIDI/);
  assert.equal(s.posts.length,0);
});

test('expiry during the save request preserves the name and requires confirmation again',async t=>{
  const s=await studio(t);
  s.record();
  await s.save();
  s.state.session=guest;
  s.state.postStatus=401;
  await s.submit();
  assert.equal(s.draft().title,'First take');
  assert.doesNotMatch(s.html(),/Download MIDI|Save privately/);
  s.state.session=owner;
  await s.save();
  assert.match(s.html(),/First take/);
  assert.equal(s.posts.length,1);
});

test('a failed list refresh after a successful save can retry without another POST',async t=>{
  const s=await studio(t);
  s.record();
  await s.save();
  s.state.listOffline=true;
  await s.submit();
  assert.equal(s.draft(),null);
  assert.match(s.heading(),/saved/i);
  assert.doesNotMatch(s.html(),/Save privately|Download MIDI/);
  await s.click('library');
  s.state.listOffline=false;
  await s.click('library');
  assert.equal(s.heading(),'My library');
  assert.equal(s.posts.length,1);
});
