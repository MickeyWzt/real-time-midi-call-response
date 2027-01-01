// Run after npm run build. Only the local Worker and an ephemeral D1 are used.
// All Worker network requests terminate in the provider fixtures below.
import assert from 'node:assert/strict';
import {createHash, randomUUID} from 'node:crypto';
import {readFileSync, readdirSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {exportJWK, generateKeyPair, SignJWT} from 'jose';
import {Miniflare, Response} from 'miniflare';

const root = fileURLToPath(new URL('../', import.meta.url));
const server = join(root, 'dist/server');
const build = JSON.parse(readFileSync(join(server, 'wrangler.json'), 'utf8'));
const modules = [build.main, ...readdirSync(server, {recursive:true}).filter(
  file => file.endsWith('.js') && file !== build.main && !file.startsWith('.'),
)].map(file => ({type:'ESModule', path:join(server, file)}));
const origin = 'https://studio.example';
const config = {
  MD_AUTH:'global', MD_ORIGIN:origin, MD_IDENTITY_KEY:'a'.repeat(64),
  GOOGLE_CLIENT_ID:'test.apps.googleusercontent.com', GOOGLE_CLIENT_SECRET:'local-only-google',
  WECHAT_APP_ID:'wx-test', WECHAT_APP_SECRET:'local-only-wechat',
  TWILIO_ACCOUNT_SID:'AC'+'1'.repeat(32), TWILIO_AUTH_TOKEN:'local-only-twilio',
  TWILIO_VERIFY_SERVICE_SID:'VA'+'2'.repeat(32),
  TURNSTILE_SITE_KEY:'local-site', TURNSTILE_SECRET_KEY:'local-only-turnstile',
};
const phone = '+12025550133'; // reserved fictional number
const verification = {
  sid:'VE'+'3'.repeat(32), service_sid:config.TWILIO_VERIFY_SERVICE_SID,
  account_sid:config.TWILIO_ACCOUNT_SID, channel:'sms', to:phone,
};
const {privateKey, publicKey} = await generateKeyPair('RS256');
const keys = [{...await exportJWK(publicKey), kid:'fixture', alg:'RS256'}];
const codes = new Map();
let sent = 0, approved = 0, providerError;
async function mockProvider(request) {
  const url = request.url;
  if (url === 'https://www.googleapis.com/oauth2/v3/certs') {
    assert.equal(request.method, 'GET');
    return Response.json({keys});
  }
  assert.equal(request.method, 'POST');
  if (url === 'https://challenges.cloudflare.com/turnstile/v0/siteverify') {
    const challenge = await request.json();
    assert.equal(challenge.secret, config.TURNSTILE_SECRET_KEY);
    assert.ok(challenge.remoteip);
    return Response.json({success:challenge.response === 'local-human', action:'sms', hostname:'studio.example'});
  }
  const form = Object.fromEntries(new URLSearchParams(await request.text()));
  if (url === 'https://oauth2.googleapis.com/token') {
    const flow = codes.get(form.code);
    assert.equal(flow?.provider, 'google');
    codes.delete(form.code);
    assert.equal(form.client_id, config.GOOGLE_CLIENT_ID);
    assert.equal(form.client_secret, config.GOOGLE_CLIENT_SECRET);
    assert.equal(form.redirect_uri, flow.redirect_uri);
    assert.equal(createHash('sha256').update(form.code_verifier).digest('base64url'), flow.code_challenge);
    const id_token = await new SignJWT({nonce:flow.nonce})
      .setProtectedHeader({alg:'RS256',kid:'fixture'}).setIssuer('https://accounts.google.com')
      .setAudience(config.GOOGLE_CLIENT_ID).setSubject('google-qa').setIssuedAt()
      .setExpirationTime('5m').sign(privateKey);
    return Response.json({id_token});
  }
  if (url === 'https://api.weixin.qq.com/sns/oauth2/access_token') {
    assert.equal(codes.get(form.code)?.provider, 'wechat');
    codes.delete(form.code);
    assert.equal(form.appid, config.WECHAT_APP_ID);
    assert.equal(form.secret, config.WECHAT_APP_SECRET);
    return Response.json({scope:'snsapi_login', openid:'wechat-qa', access_token:'local-only'});
  }
  const verify = 'https://verify.twilio.com/v2/Services/'+verification.service_sid+'/';
  assert.equal(request.headers.get('authorization'), 'Basic '+btoa(verification.account_sid+':'+config.TWILIO_AUTH_TOKEN));
  if (url === verify+'Verifications') {
    assert.deepEqual(form, {To:phone, Channel:'sms'});
    sent++;
    return Response.json({...verification, status:'pending'}, {status:201});
  }
  if (url === verify+'VerificationCheck') {
    assert.equal(form.VerificationSid, verification.sid);
    const ok = form.Code === '123456' && approved < sent;
    if (ok) approved++;
    return Response.json({...verification, status:ok ? 'approved' : 'pending'});
  }
  throw Error('Unexpected outbound request blocked');
}

const mf = new Miniflare({
  modules, modulesRoot:server, compatibilityDate:build.compatibility_date,
  compatibilityFlags:build.compatibility_flags, cf:false, bindings:config,
  d1Databases:['DB'], d1Persist:false,
  async outboundService(request) {
    try { return await mockProvider(request); }
    catch (error) {
      providerError ??= error;
      return new Response(null, {status:500});
    }
  },
});

let requests = 0;
function browser(ip) {
  const cookies = new Map();
  let scope;
  async function request(path, body, expected=200, method=body ? 'POST':'GET', extra={}) {
    const headers = new Headers({'cf-connecting-ip':ip, ...extra});
    if (scope) headers.set('x-md-account', scope);
    if (cookies.size) headers.set('cookie', [...cookies].map(([k,v])=>k+'='+v).join('; '));
    if (body) {
      headers.set('origin', origin);
      headers.set('content-type', 'application/json');
    }
    const response = await mf.dispatchFetch(origin+'/api/'+path, {
      method, headers, redirect:'manual', body:body && JSON.stringify(body),
    });
    if (providerError) throw providerError;
    const label = '#' + (++requests) + ' ' + method + ' ' + path.split('?')[0];
    const raw = await response.text();
    assert.equal(response.status, expected, label+' returned '+response.status+' '+raw.slice(0,180));
    assert.match(response.headers.get('cache-control') ?? '', /no-store/, label);
    for (const cookie of response.headers.getSetCookie()) {
      const pair = cookie.split(';')[0];
      const k = pair.slice(0, pair.indexOf('=')), v = pair.slice(pair.indexOf('=')+1);
      if (!v || /;\s*Max-Age=0/i.test(cookie)) cookies.delete(k);
      else {
        assert.match(cookie, /;\s*Secure/i, label);
        assert.match(cookie, /;\s*HttpOnly/i, label);
        assert.match(cookie, /;\s*SameSite=Lax/i, label);
        cookies.set(k,v);
      }
    }
    if (expected === 303) return new URL(response.headers.get('location'), origin);
    const result = JSON.parse(raw);
    if (path === 'session') scope = result.scope;
    return result;
  }
  async function oauth(provider, link=false, error=null) {
    const start = await request('auth/start', {provider,link});
    const url = new URL(start.url);
    assert.equal(url.origin, provider === 'google' ? 'https://accounts.google.com' : 'https://open.weixin.qq.com');
    const flow = Object.fromEntries(url.searchParams);
    const callback = 'auth/callback/'+provider;
    assert.equal(flow.redirect_uri, origin+'/api/'+callback);
    assert.ok(flow.state);
    const code = randomUUID();
    codes.set(code, {provider,...flow});
    const redirect = await request(callback+'?'+new URLSearchParams({state:flow.state, code}), null, 303);
    assert.equal(redirect.origin + redirect.pathname, origin+'/studio');
    assert.equal(redirect.searchParams.get('resume'), '1');
    assert.equal(redirect.searchParams.get('authError'), error, provider+' OAuth callback');
    assert.ok(!codes.has(code), 'The provider code was exchanged');
    return request('session');
  }
  return {request, oauth};
}

const take = {
  bpm:120, variant:'peer', timbre:'piano', level:72, delay:0,
  notes:[{p:60,v:7,t:0,d:5,ai:false},{p:60,v:8,t:15,d:5,ai:true}], pedals:[],
};
const id = randomUUID();
const A = browser('192.0.2.10'), B = browser('192.0.2.20');
try {
  const db = await mf.getD1Database('DB');
  const dir = join(root, 'drizzle');
  for (const file of readdirSync(dir).filter(name => /^\d+_.+\.sql$/.test(name)).sort()) {
    const sql = readFileSync(join(dir,file),'utf8').split('--> statement-breakpoint');
    for (const statement of sql) if (statement.trim()) await db.prepare(statement).run();
  }
  const guest = await A.request('session', null, 200, 'GET', {
    'oai-authenticated-user-id':'qa', 'oai-authenticated-user-email':'qa@example.invalid',
  });
  assert.equal(guest.signedIn, false);
  assert.deepEqual([...guest.providers].sort(), ['google','phone','wechat']);
  await A.request('works', null, 401);
  const cancelled = await A.request('auth/start', {provider:'google',link:false});
  const state = new URL(cancelled.url).searchParams.get('state');
  const cancel = 'auth/callback/google?error=access_denied&state='+state;
  assert.equal((await A.request(cancel,null,303)).searchParams.get('authError'), 'cancelled');
  assert.equal((await A.request(cancel,null,303)).searchParams.get('authError'), 'expired');
  assert.equal((await A.request('session')).signedIn, false);
  const google = await A.oauth('google');
  assert.equal(google.provider, 'google');
  assert.equal(google.signedIn, true);
  assert.equal(google.profile, null);
  await A.request('account', {alias:'QA A',accept:true}, 201);
  const owner = (await A.request('session')).scope;
  assert.ok(owner);
  await A.request('works', {id,title:'Private A',take}, 201);
  const linked = await A.oauth('wechat', true);
  assert.equal(linked.scope, owner);
  assert.deepEqual([...linked.linked].sort(), ['google','wechat']);
  await A.request('auth/logout', {});
  assert.equal((await A.request('session')).signedIn, false);
  const wechat = await A.oauth('wechat');
  assert.equal(wechat.provider, 'wechat');
  assert.equal(wechat.scope, owner);
  assert.equal(wechat.profile.alias, 'QA A');
  assert.deepEqual((await A.request('works/'+id)).take, take);
  console.log('PASS simulated Google registration, save, WeChat linking, logout and return to the same library');

  const smsRequest = {phone,link:false,turnstile:'local-human',consent:true};
  await B.request('auth/send', {...smsRequest,consent:false}, 400);
  await B.request('auth/send', {...smsRequest,turnstile:'invalid'}, 403);
  assert.equal(sent, 0);
  await B.request('auth/send', smsRequest);
  await B.request('auth/send', smsRequest, 429);
  assert.equal(sent, 1);
  await B.request('auth/verify', {phone,link:false,code:'999999'}, 400);
  assert.equal(approved, 0);
  assert.equal((await B.request('session')).signedIn, false);
  await B.request('auth/verify', {phone,link:false,code:'123456'});
  assert.equal(approved, 1);
  const sms = await B.request('session');
  assert.equal(sms.provider, 'phone');
  assert.equal(sms.signedIn, true);
  await B.request('account', {alias:'QA B',accept:true}, 201);
  const phoneOwner = (await B.request('session')).scope;
  assert.ok(phoneOwner && phoneOwner !== owner);
  assert.deepEqual((await B.request('works')).works, []);
  await B.request('works/'+id, null, 404);
  await B.request('works/'+id+'/midi', null, 404);
  const conflict = await B.oauth('wechat', true, 'linked');
  assert.equal(conflict.scope, phoneOwner);
  assert.deepEqual(conflict.linked, ['phone']);
  await B.request('works', {id,title:'Private B',take}, 201);
  assert.equal((await A.request('works/'+id)).title, 'Private A');
  assert.equal((await B.request('works/'+id)).title, 'Private B');
  console.log('PASS simulated Turnstile, SMS verification, protected works, linked-identity conflict and owner isolation');

  await A.request('account', {confirm:'DELETE'}, 200, 'DELETE');
  assert.equal((await A.request('session')).signedIn, false);
  assert.equal((await B.request('works/'+id)).title, 'Private B');
  await B.request('account', {confirm:'DELETE'}, 200, 'DELETE');
  assert.equal((await B.request('session')).signedIn, false);
  for (const table of ['accounts','works','identities','sessions']) {
    assert.equal(await db.prepare('SELECT count(*) AS n FROM '+table).first('n'), 0, table);
  }
  console.log('PASS deletion and session revocation. '+requests+' local Worker responses checked. All providers mocked.');
} finally {
  await mf.dispose();
}
