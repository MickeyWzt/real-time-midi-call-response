// Node 22+ smoke test against the local, migrated Wrangler preview only.
// Simulated Sites identity headers do not test the hosted sign-in flow.
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';

const origin = 'http://127.0.0.1:8795';
const A = 'qa-a-' + randomUUID();
const B = 'qa-b-' + randomUUID();
const id = randomUUID();
const path = 'works/' + id;
const enrolled = new Set();
const sample = {
  id, title: 'QA test',
  take: {
    bpm: 120, variant: 'peer', timbre: 'piano', level: 72, delay: 0,
    notes: [{p: 60, v: 7, t: 0, d: 5, ai: false}, {p: 60, v: 8, t: 15, d: 5, ai: true}],
    pedals: [{t: 0, down: true}, {t: 10, down: false}],
  },
};
let requests = 0;
async function request(user, method, endpoint, expected, body, options = {}) {
  const headers = new Headers();
  if (user) {
    assert.ok(user === A || user === B);
    headers.set('oai-authenticated-user-id', user);
    headers.set('oai-authenticated-user-email', user + '@example.invalid');
    if (!options.omitScope) headers.set('x-md-account', options.scope ?? user);
  }
  if (method !== 'GET') {
    headers.set('origin', options.origin ?? origin);
    headers.set('content-type', 'application/json');
  }
  const url = new URL('/api/' + endpoint, origin);
  assert.equal(url.origin, origin);
  const response = await fetch(url, {
    method, headers, redirect: 'error', signal: AbortSignal.timeout(10000),
    body: body === undefined ? undefined : JSON.stringify(body)
  });
  requests++;
  const label = '#' + requests + ' ' + (user === A ? 'A' : user === B ? 'B' : 'guest')
    + ' ' + method + ' ' + endpoint;
  assert.equal(response.status, expected, label + ' status ' + response.status + ', expected ' + expected);
  assert.match(response.headers.get('cache-control') ?? '', /no-store/, label + ' missing no-store');
  if (expected === 200 && endpoint.endsWith('/midi')) {
    assert.match(response.headers.get('content-type'), /^audio\/midi/);
    assert.match(response.headers.get('content-disposition'), /^attachment.*\.mid/);
    return Buffer.from(await response.arrayBuffer());
  }
  assert.match(response.headers.get('content-type') ?? '', /application\/json/, label + ' JSON');
  const result = await response.json();
  if (expected >= 400) {
    assert.equal(typeof result.error, 'string');
    assert.deepEqual(Object.keys(result), ['error']);
  }
  return result;
}
const get = (who, endpoint, status = 200, options) => request(who, 'GET', endpoint, status, undefined, options);
const post = (who, endpoint, body, status = 201, options) => request(who, 'POST', endpoint, status, body, options);
const patch = (who, endpoint, body, status = 200) => request(who, 'PATCH', endpoint, status, body);
const del = (who, endpoint, confirm, status = 200) => request(who, 'DELETE', endpoint, status, {confirm});
const session = who => get(who, 'session', 200, {omitScope:true});
async function removeAccount(user) {
  assert.ok(enrolled.has(user));
  await del(user, 'account', 'DELETE');
  enrolled.delete(user);
  assert.equal((await session(user)).profile, null);
}

function checkMidi(bytes) {
  assert.equal(bytes.toString('ascii', 0, 4), 'MThd');
  assert.equal(bytes.readUInt32BE(4), 6);
  assert.equal(bytes.readUInt16BE(8), 1);
  assert.equal(bytes.readUInt16BE(10), 3);
  assert.ok(bytes.readUInt16BE(12) > 0);
  let pos = 14;
  for (const [i,name] of ['Tempo','You','AI'].entries()) {
    assert.equal(bytes.toString('ascii', pos, pos+4), 'MTrk');
    const length = bytes.readUInt32BE(pos+4);
    pos += 8;
    const track = bytes.subarray(pos, pos+length);
    assert.equal(track.length, length);
    assert.ok(track.includes(Buffer.from(name)));
    assert.equal(track.subarray(-3).toString('hex'), 'ff2f00');
    if (i === 0) assert.ok(track.includes(Buffer.from([0xff,0x51,3,7,0xa1,0x20])));
    if (i === 1) {
      assert.ok(track.includes(Buffer.from([0x90,60,7])));
      assert.ok(track.includes(Buffer.from([0xb0,64,127])));
      assert.ok(track.includes(Buffer.from([0xb0,64,0])));
    }
    if (i === 2) assert.ok(track.includes(Buffer.from([0x91,60,8])));
    pos += length;
  }
  assert.equal(pos, bytes.length);
}

try {
  const guest = await session(null);
  assert.equal(guest.signedIn, false);
  assert.match(guest.signIn, /^\/signin-with-chatgpt\?/);
  await get(null, 'works', 401);
  await post(null, 'account', {alias:'Guest',accept:true}, 401);
  await post(null, 'works', sample, 401);
  for (const who of [A,B]) {
    const s = await session(who);
    assert.ok(s.signedIn && s.scope === who && s.profile === null, 'Expected an unused local synthetic identity');
    await get(who, 'works', 403);
    await get(who, 'works', 409, {omitScope:true});
    await post(who, 'account', {alias:'Test',accept:false}, 400);
    await post(who, 'account', {alias:'Test',accept:true}, 403, {origin:'https://example.invalid'});
    await post(who, 'account', {alias:'Test',accept:true});
    enrolled.add(who);
    await patch(who, 'account', {alias:who === A ? 'QA A' : 'QA B'});
    assert.equal((await session(who)).profile.alias, who === A ? 'QA A' : 'QA B');
    assert.deepEqual((await get(who, 'works')).works, []);
  }
  console.log('PASS guest, registration, consent, profile, origin and scope guards');
  await post(A,'works',{...sample,owner:B},400);
  await post(A,'works',{...sample,title:'   '},400);
  await post(A,'works',{...sample,take:{...sample.take,notes:[]}},400);
  await post(A,'works',{...sample,take:{...sample.take,notes:[{...sample.take.notes[0],v:128}]}},400);
  await post(A,'works',{...sample,take:{...sample.take,notes:[{...sample.take.notes[0],t:1800000}]}},413);
  await post(A,'works',sample,409,{scope:B});
  assert.deepEqual((await get(A,'works')).works, []);
  assert.equal((await post(A,'works',sample)).id,id);
  await post(A,'works',sample,200);
  await post(A,'works',{...sample,title:'Duplicate'},409);
  const listed = (await get(A,'works')).works;
  assert.equal(listed.length,1);
  assert.ok(!('take' in listed[0]) && !('owner' in listed[0]));
  assert.deepEqual([listed[0].id,listed[0].duration,listed[0].human,listed[0].ai],[id,20,1,1]);
  assert.deepEqual((await get(A,path)).take,sample.take);
  const midi = await get(A,path+'/midi');
  checkMidi(midi);
  console.log('PASS validated save, retry, conflict, list, restore and MIDI format 1 ('+midi.length+' bytes)');
  await get(null,path,401);
  await get(null,path+'/midi',401);
  await get(B,path,409,{scope:A});
  await get(B,path,404);
  await get(B,path+'/midi',404);
  await patch(B,path,{title:'Denied'},404);
  await del(B,path,true,404);
  assert.deepEqual((await get(B,'works')).works,[]);
  const other = {...sample,title:'Test B',take:{...sample.take,notes:sample.take.notes.slice(0,1)}};
  await post(B,'works',other);
  assert.notDeepEqual(await get(B,path+'/midi'),midi);
  await patch(A,path,{title:'Updated A'});
  await patch(A,path,{starred:true});
  const savedA = await get(A,path);
  assert.deepEqual([savedA.title,savedA.starred],['Updated A',1]);
  assert.deepEqual(await get(A,path+'/midi'),midi);
  const savedB = await get(B,path);
  assert.deepEqual([savedB.title,savedB.starred,savedB.take],['Test B',0,other.take]);
  await del(A,path,false,400);
  await del(A,path,true);
  await get(A,path,404);
  await get(A,path+'/midi',404);
  assert.equal((await get(B,path)).title,'Test B');
  console.log('PASS two independent owners with same work ID, rename, star, delete and MIDI isolation');
  await post(A,'works',sample);
  await del(A,'account','',400);
  await removeAccount(A);
  await get(A,'works',403);
  await post(A,'account',{alias:'New A',accept:true});
  enrolled.add(A);
  assert.deepEqual((await get(A,'works')).works,[]);
  await get(A,path+'/midi',404);
  assert.deepEqual((await get(B,path)).take,other.take);
  await removeAccount(A);
  await removeAccount(B);
  console.log('PASS account deletion, re-registration and cleanup. '+requests+' local API responses verified.');
} finally {
  for (const user of [...enrolled]) {
    await removeAccount(user).catch(() => console.warn('Local QA profile cleanup failed for '+user));
  }
}
