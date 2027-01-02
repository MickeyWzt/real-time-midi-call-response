// Run after the production build. All identities, events, keys and D1 data
// are synthetic. Miniflare routes every outbound request to the stub below.
import assert from 'node:assert/strict';
import {createHash, createHmac, randomUUID} from 'node:crypto';
import {readFileSync, readdirSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {exportJWK, generateKeyPair, SignJWT} from 'jose';
import {Miniflare, Response} from 'miniflare';

const root = fileURLToPath(new URL('../', import.meta.url));
const server = join(root, 'dist/server');
const build = JSON.parse(readFileSync(join(server, 'wrangler.json'), 'utf8'));
const files = readdirSync(server, {recursive:true}).filter(
  file => file.endsWith('.js') && file !== build.main && !file.startsWith('.'),
);
const origin = 'https://studio.example';
const owner = 'google-qa';
const config = {
  MD_AUTH:'global', MD_ORIGIN:origin, MD_IDENTITY_KEY:'a'.repeat(64),
  GOOGLE_CLIENT_ID:'test.apps.googleusercontent.com', GOOGLE_CLIENT_SECRET:'local-only-google',
};
config.MD_ADMIN_SUBJECT = createHmac('sha256', config.MD_IDENTITY_KEY)
  .update(JSON.stringify(['google','accounts.google.com',owner])).digest('hex');
const {privateKey,publicKey} = await generateKeyPair('RS256');
const keys = [{...await exportJWK(publicKey), kid:'fixture', alg:'RS256'}];
const codes = new Map();
let providerError;
const mf = new Miniflare({
  modules:[build.main,...files].map(file=>({type:'ESModule',path:join(server,file)})),
  modulesRoot:server, compatibilityDate:build.compatibility_date,
  compatibilityFlags:build.compatibility_flags, cf:false, bindings:config,
  d1Databases:['DB'], d1Persist:false,
  async outboundService(request) {
    try {
      if (request.url === 'https://www.googleapis.com/oauth2/v3/certs') return Response.json({keys});
      assert.equal(request.url, 'https://oauth2.googleapis.com/token');
      const form = new URLSearchParams(await request.text());
      const flow = codes.get(form.get('code'));
      assert.ok(flow);
      codes.delete(form.get('code'));
      assert.equal(form.get('redirect_uri'), origin+'/api/auth/callback/google');
      assert.equal(createHash('sha256').update(form.get('code_verifier')).digest('base64url'), flow.code_challenge);
      const id_token = await new SignJWT({nonce:flow.nonce})
        .setProtectedHeader({alg:'RS256',kid:'fixture'}).setIssuer('https://accounts.google.com')
        .setAudience(config.GOOGLE_CLIENT_ID).setSubject(flow.subject).setIssuedAt()
        .setExpirationTime('5m').sign(privateKey);
      return Response.json({id_token});
    } catch (error) {
      providerError ??= error;
      return new Response(null,{status:500});
    }
  },
});

let checks = 0;
function client(ip) {
  const jar = new Map();
  async function request(path, body=null, expected=200, extra={}) {
    const headers = new Headers({'cf-connecting-ip':ip, ...(body ? {origin,'content-type':'application/json'} : {}), ...extra});
    if (jar.size) headers.set('cookie',[...jar].map(([k,v])=>k+'='+v).join('; '));
    const response = await mf.dispatchFetch(origin+'/api/'+path, {
      method:body?'POST':'GET', headers, redirect:'manual', body:body && JSON.stringify(body),
    });
    if (providerError) throw providerError;
    const label = '#'+(++checks)+' '+path.split('?')[0];
    const raw = await response.text();
    assert.equal(response.status,expected,label+' status');
    if (path.startsWith('admin/')) assert.match(response.headers.get('cache-control') ?? '',/no-store/,label);
    for (const cookie of response.headers.getSetCookie()) {
      const [name,value] = cookie.split(';')[0].split('=');
      if (!value || /;\s*Max-Age=0/i.test(cookie)) jar.delete(name);
      else {
        assert.match(cookie,/;\s*Secure/i,label);
        assert.match(cookie,/;\s*HttpOnly/i,label);
        assert.match(cookie,/;\s*SameSite=Lax/i,label);
        jar.set(name,value);
      }
    }
    if (expected === 303) return new URL(response.headers.get('location'),origin);
    if (expected === 204) return assert.equal(raw,'');
    if (expected >= 400) assert.doesNotMatch(raw,/"(totals|series|countries|accounts|retention|members)"/,label);
    return JSON.parse(raw);
  }
  async function signIn(subject, mode='admin') {
    const admin=mode!=='studio';
    const start = admin ? await request('admin/login',mode==='join'?{join:true}:{}) :
      await request('auth/start',{provider:'google',link:false});
    const url = new URL(start.url), flow = Object.fromEntries(url.searchParams);
    assert.equal(url.origin,'https://accounts.google.com');
    assert.equal(flow.redirect_uri,origin+'/api/auth/callback/google');
    assert.ok(flow.state && flow.nonce && flow.code_challenge);
    const code = randomUUID();
    codes.set(code,{...flow,subject});
    const destination = await request('auth/callback/google?'+new URLSearchParams({state:flow.state,code}),null,303);
    assert.equal(destination.origin+destination.pathname,origin+(admin?'/admin':'/studio'));
    assert.equal(destination.searchParams.get('error'),mode==='denied'?'denied':null);
    assert.equal(codes.has(code),false);
  }
  return {request,signIn};
}

const dashboard = 'admin/overview?days=7';
const other = client('192.0.2.1'), admin = client('192.0.2.2'), guest = client('192.0.2.3');
const foreign = {origin:'https://unrelated.example'};
try {
  const db = await mf.getD1Database('DB');
  const dir = join(root,'drizzle');
  for (const file of readdirSync(dir).filter(name=>/^\d+_.+\.sql$/.test(name)).sort()) {
    for (const statement of readFileSync(join(dir,file),'utf8').split('--> statement-breakpoint')) {
      if (statement.trim()) await db.prepare(statement).run();
    }
  }
  await guest.request(dashboard,null,401);
  await guest.request('admin/login',{},403,foreign);
  await other.signIn('regular-player','denied');
  await other.request(dashboard,null,401);
  assert.equal((await other.request('session')).signedIn,false);
  await other.signIn('regular-player','studio');
  const scope = (await other.request('session')).scope;
  const account = {'x-md-account':scope};
  await other.request('account',{alias:'Private profile',accept:true},201,account);
  const id = randomUUID();
  await other.request('works',{id,title:'Private work',take:{
    bpm:120,variant:'peer',timbre:'piano',level:72,delay:0,
    notes:[{p:60,v:7,t:0,d:5,ai:false}],pedals:[],
  }},201,account);
  await other.request(dashboard,null,401,account);
  await admin.signIn(owner);
  assert.equal((await admin.request('session')).signedIn,false);
  await admin.request('works',null,401);
  await admin.request('admin/overview?days=999',null,400);
  const empty = await admin.request(dashboard);
  assert.equal(empty.accounts,1);
  assert.equal(empty.works,1);
  assert.equal(empty.totals.signups,1);
  assert.equal(empty.totals.visit,0);
  assert.deepEqual(empty.retention,{eligible:0,returned:0});
  console.log('PASS Google owner check and separation of admin and library access');

  const access='admin/access';
  const viewer=client('192.0.2.4'), secondDevice=client('192.0.2.5'), applicant=client('192.0.2.6');
  assert.equal(empty.role,'owner');
  const initial=await admin.request(access);
  assert.equal(initial.role,'owner');
  assert.deepEqual(initial.members,[]);
  await guest.request(access,null,401);
  await other.request(access,null,401,account);
  await guest.request('admin/login',{join:true},403,foreign);
  await viewer.signIn('collaborator','join');
  const pending=await viewer.request(access);
  assert.equal(pending.role,'pending');
  assert.match(pending.code,/^[A-Z0-9]{4}-[A-Z0-9]{4}-[A-Z0-9]{4}$/);
  assert.ok(Number.isSafeInteger(pending.requested));
  assert.equal(pending.expires-pending.requested,86400000);
  assert.ok(!('members' in pending));
  await viewer.signIn('collaborator','join');
  const repeat=await viewer.request(access);
  assert.equal(repeat.code,pending.code);
  assert.equal(repeat.expires,pending.expires);
  await viewer.request(dashboard,null,401);
  const approve={action:'approve',code:pending.code,label:'Test collaborator'};
  const revoke={action:'revoke',code:pending.code};
  await guest.request(access,approve,401);
  await viewer.request(access,approve,403,{'x-md-account':scope});
  await admin.request(access,approve,403,foreign);
  assert.ok((await admin.request(access)).members.some(m=>m.code===pending.code&&m.approved===null));
  await admin.request(access,approve,204);
  const approved=(await admin.request(access)).members.find(m=>m.code===pending.code);
  assert.equal(approved.label,approve.label);
  assert.ok(approved.approved>=pending.requested);
  const viewerAccess=await viewer.request(access);
  assert.equal(viewerAccess.role,'viewer');
  assert.ok(!('members' in viewerAccess));
  const report=await viewer.request(dashboard);
  assert.equal(report.role,'viewer');
  assert.deepEqual(report.totals,empty.totals);
  for (const hidden of [approve.label,pending.code,'Private profile','Private work',id,scope]) {
    assert.ok(!JSON.stringify(report).includes(hidden),'Viewers receive anonymous aggregates only');
  }
  assert.equal((await viewer.request('session')).signedIn,false);
  await viewer.request('works',null,401,account);
  await viewer.request(access,revoke,403);
  await secondDevice.signIn('collaborator');
  assert.equal((await secondDevice.request(dashboard)).role,'viewer');
  console.log('PASS Google application, owner-only approval and read-only analytics on two devices');

  await admin.request(access,revoke,204);
  await admin.request(access,approve,409);
  await viewer.request(access,null,401);
  await secondDevice.request(dashboard,null,401);
  await applicant.signIn('collaborator','denied');
  await applicant.signIn('collaborator','join');
  const replacement=await applicant.request(access);
  assert.notEqual(replacement.code,pending.code);
  await admin.request(access,{...approve,code:replacement.code},204);
  assert.equal((await applicant.request(dashboard)).role,'viewer');
  // Re-approval must never restore sessions issued before revocation.
  await viewer.request(dashboard,null,401);
  await secondDevice.request(dashboard,null,401);
  await admin.request(access,{action:'revoke',code:replacement.code},204);
  await applicant.request(dashboard,null,401);

  await applicant.signIn('candidate','join');
  const declined=await applicant.request(access);
  await admin.request(access,{action:'deny',code:declined.code},204);
  await applicant.request(access,null,401);
  await admin.request(access,{...approve,code:declined.code},409);
  await viewer.signIn('candidate','join');
  const fresh=await viewer.request(access);
  assert.notEqual(fresh.code,declined.code);
  await admin.request(access,{...approve,code:fresh.code},204);
  await applicant.request(dashboard,null,401);
  await admin.request(access,{action:'revoke',code:fresh.code},204);
  await applicant.signIn('late','join');
  const expired=await applicant.request(access);
  await db.prepare('UPDATE dashboard_access SET requested=? WHERE code=?')
    .bind(Date.now()-86400001,expired.code).run();
  await applicant.request(access,null,401);
  await admin.request(access,{...approve,code:expired.code},409);
  assert.deepEqual((await admin.request(access)).members,[]);
  await applicant.signIn('late','join');
  const renewed=await applicant.request(access);
  assert.equal(renewed.role,'pending');
  assert.notEqual(renewed.code,expired.code);
  await admin.request(access,{action:'deny',code:renewed.code},204);
  assert.equal((await other.request('session')).scope,scope);
  console.log('PASS revocation, denial, expired applications, stale sessions and studio isolation');

  const a=randomUUID(), b=randomUUID(), c=randomUUID();
  await guest.request('metrics',{visitor:a,event:'visit'},403,foreign);
  await guest.request('metrics',{visitor:a,event:'visit',notes:[]},400);
  await guest.request('metrics',{visitor:a,event:'visit',email:'guest@example.invalid'},400);
  await guest.request('metrics',{visitor:'invalid',event:'visit'},400);
  await guest.request('metrics',{visitor:a,event:'unrecognized'},400);
  assert.equal((await admin.request(dashboard)).totals.visit,0);
  for (const [visitor,events] of [
    [a,'visit visit studio play download download complete ready attempt reply reply'],
    [b,'visit studio play download attempt error'],
    [c,'visit studio complete ready reply'],
  ]) {
    for (const event of events.split(' ')) await guest.request('metrics',{visitor,event},204);
  }
  const today = await admin.request('admin/overview?days=1');
  assert.equal(today.days,1);
  assert.equal(today.series.length,1);
  assert.equal(today.series[0].date,new Date(today.asOf).toISOString().slice(0,10));
  for (const [field,value] of Object.entries({
    visit:3,studio:3,play:2,download:2,complete:2,ready:2,attempt:2,reply:2,error:1,finished:1,answered:1,
  })) assert.equal(today.totals[field],value,field);
  assert.equal(today.series[0].visit,3);
  console.log('PASS strict event schema, same-origin checks, deduplication and matched conversions');

  const day = Math.floor(today.asOf/86400000);
  // Two first visits with a complete following day, one next-day return.
  // Neither yesterday's new visitor nor today's visitors are mature cohorts.
  const returning = createHash('sha256').update('returning').digest('hex');
  for (const [ago,key] of [[4,'returning'],[3,'returning'],[3,'once'],[1,'new']]) {
    const visitor = createHash('sha256').update(key).digest('hex');
    await db.prepare('INSERT INTO analytics_daily(day,visitor,flags) VALUES(?,?,1)').bind(day-ago,visitor).run();
  }
  await db.prepare('INSERT INTO analytics_views(day,country,views) VALUES(?,?,?)').bind(day-2,'SG',12).run();
  const week = await admin.request(dashboard);
  assert.equal(week.series.length,7);
  assert.equal(week.totals.views,12);
  assert.ok(week.countries.some(row=>row.country==='SG' && row.views===12));
  assert.equal(week.totals.visit,6);
  assert.deepEqual(week.retention,{eligible:2,returned:1});
  assert.equal((await admin.request('admin/overview?days=30')).series.length,30);
  for (const hidden of [a,b,c,scope,id,'Private work','Private profile','regular-player',returning,config.MD_ADMIN_SUBJECT]) {
    assert.ok(!JSON.stringify(week).includes(hidden),'Dashboard exposes aggregates only');
  }
  await admin.request('admin/logout',{},403,foreign);
  await admin.request(dashboard);
  const requestPage=async (route,headers={})=>{
    const res=await mf.dispatchFetch(origin+route,{headers:{accept:'text/html',...headers}});
    assert.equal(res.status,200,route);
    const body=await res.text();
    return {body,headers:res.headers};
  };
  const shell=await requestPage('/admin');
  assert.match(shell.headers.get('cache-control'),/no-store/);
  assert.match(shell.headers.get('content-security-policy'),/frame-ancestors 'none'/);
  assert.ok(shell.body.includes('/admin.js'));
  assert.ok((await requestPage('/')).body.includes('data-md-analytics'));
  assert.ok((await requestPage('/studio')).body.includes('data-md-analytics'));
  await requestPage('/studio',{purpose:'prefetch'});
  assert.ok((await requestPage('/privacy')).body.includes('analytics-options'));
  // Page counters run via ctx.waitUntil so they cannot delay piano playback.
  for(let i=0;i<30;i++){
    if((await admin.request(dashboard)).totals.views>=14)break;
    await new Promise(done=>setTimeout(done,25));
  }
  assert.equal((await admin.request(dashboard)).totals.views,14);
  await guest.request('metrics',{visitor:randomUUID(),event:'play'},204,{'sec-gpc':'1'});
  assert.equal((await admin.request(dashboard)).totals.play,2);
  await admin.request('admin/logout',{},204);
  await admin.request(dashboard,null,401);
  await admin.signIn(owner);
  await db.prepare("UPDATE sessions SET expires=0 WHERE provider='admin-google'").run();
  await admin.request(dashboard,null,401);
  console.log('PASS page counts, opt-out signal, admin expiry and private responses');
  console.log('PASS UTC cohorts, region totals, privacy and logout. '+checks+' local responses checked.');
} finally {
  await mf.dispose();
}
