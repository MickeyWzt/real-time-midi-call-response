import {createHash, createHmac, randomBytes} from 'node:crypto';
import {z} from 'zod';
import {json, fail, headers, read} from './http';
import {manageAccess,pendingLifetime,resolveAccess,viewerReference} from './dashboard-access';
import {oauthEnabled, authorizeUrl, exchangeCode, type OAuthProvider} from './oauth';
import {smsEnabled, normalizePhone, checkHuman, sendSms, verifySms} from './sms';

type Config = Cloudflare.Env;
type Provider = OAuthProvider | 'phone';
type Session = {digest:string; provider:Provider; subject:string; owner:string; created:number};
type Flow = {verifier:string; nonce:string; session:string};
const minute = 60_000, day = 1440*minute;
const flowSeconds = 10*60;
const sessionSeconds = 7*24*3600;
const random = () => randomBytes(32).toString('hex');
const digest = (input:string) => createHash('sha256').update(input).digest('hex');
const keyed = (cfg:Config, ...values:string[]) =>
  createHmac('sha256',cfg.MD_IDENTITY_KEY!).update(JSON.stringify(values)).digest('hex');

function ready(cfg:Config, url:URL) {
  return cfg.MD_AUTH === 'global' && cfg.MD_ORIGIN === url.origin &&
    (url.protocol === 'https:' || ['127.0.0.1','localhost','[::1]'].includes(url.hostname)) &&
    /^[a-f0-9]{64}$/i.test(cfg.MD_IDENTITY_KEY ?? '');
}
export function methods(cfg:Config, url:URL) {
  const providers:Provider[]=[];
  if(ready(cfg,url)){
    for(const p of ['google','wechat'] as const) if(oauthEnabled(cfg,p)) providers.push(p);
    if(smsEnabled(cfg)) providers.push('phone');
  }
  return {providers, turnstileKey:providers.includes('phone') ? cfg.TURNSTILE_SITE_KEY : undefined};
}
function cookieName(url:URL, name:string){
  return (url.protocol==='https:' ? '__Host-' : 'local-')+'md-'+name;
}
function cookieId(req:Request,name:string) {
  const prefix = cookieName(new URL(req.url),name)+'=';
  const value = req.headers.get('cookie')?.split(';').map(s=>s.trim()).find(s=>s.startsWith(prefix))?.slice(prefix.length);
  return value && /^[a-f0-9]{64}$/.test(value) ? digest(value) : '';
}
function setCookie(res:Response, url:URL, name:string, token='', seconds=0) {
  const attrs = '; Path=/; HttpOnly; SameSite=Lax; Max-Age='+seconds+(url.protocol==='https:' ? '; Secure' : '');
  res.headers.append('Set-Cookie',cookieName(url,name)+'='+token+attrs);
  return res;
}

export async function getSession(req:Request, cfg:Config):Promise<Session|null> {
  if(!ready(cfg,new URL(req.url))) return null;
  const id=cookieId(req,'session');
  if(!id) return null;
  return cfg.DB!.prepare("SELECT digest,owner,provider,subject,created FROM sessions WHERE digest=? AND expires>? AND provider IN ('google','wechat','phone')")
    .bind(id,Date.now()).first<Session>();
}

// Periodic cleanup by the independent Worker. Expiration is
// checked in every read, independently of when the cleanup job runs.
export async function prune(db:D1Database){
  const now=Date.now();
  await db.batch([
    db.prepare('DELETE FROM flows WHERE expires<=?').bind(now),
    db.prepare('DELETE FROM sessions WHERE expires<=?').bind(now),
    db.prepare('DELETE FROM limits WHERE expires<=?').bind(now),
    db.prepare('DELETE FROM sms_consent WHERE created<=?').bind(now-90*day),
    db.prepare('DELETE FROM dashboard_access WHERE approved IS NULL AND requested<=?').bind(now-pendingLifetime),
  ]);
}
export async function allow(db:D1Database,bucket:string,limit:number,ttl:number) {
  const now=Date.now();
  const result=await db.prepare(
    'INSERT INTO limits(bucket,count,expires) VALUES(?,1,?) ON CONFLICT(bucket) DO UPDATE SET '+
    'count=CASE WHEN expires<=? THEN 1 ELSE count+1 END, '+
    'expires=CASE WHEN expires<=? THEN excluded.expires ELSE expires END '+
    'WHERE expires<=? OR count<? RETURNING count'
  ).bind(bucket,now+ttl,now,now,now,limit).first();
  return !!result;
}

export async function register(db:D1Database,s:Session,alias:string){
  const now=Date.now();
  try {
    // One transaction. A simultaneous signup for the same identity can win
    // only once. Never create an unattached account on a uniqueness failure.
    await db.batch([
      db.prepare('INSERT INTO accounts(owner,alias,created) SELECT owner,?,? FROM sessions WHERE digest=? AND expires>?')
        .bind(alias,now,s.digest,now),
      db.prepare('INSERT INTO identities(provider,subject,owner,created) VALUES(?,?,?,?)')
        .bind(s.provider,s.subject,s.owner,now),
      db.prepare('UPDATE sessions SET expires=? WHERE digest=?').bind(now+sessionSeconds*1000,s.digest),
    ]);
  } catch (e) {
    if(!String(e).includes('constraint')) throw e;
    return fail('Account changed. Sign out and sign in again.',409);
  }
  return json({ok:true},201);
}

export async function removeAccount(db:D1Database,s:Session,url:URL){
  await db.batch([
    db.prepare('DELETE FROM flows WHERE session IN (SELECT digest FROM sessions WHERE owner=?)').bind(s.owner),
    db.prepare('DELETE FROM sessions WHERE owner=?').bind(s.owner),
    db.prepare('DELETE FROM accounts WHERE owner=?').bind(s.owner),
  ]);
  return setCookie(setCookie(json({ok:true}),url,'session'),url,'flow');
}

function returnToStudio(error?:'failed'|'linked'|'expired'|'cancelled') {
  const location='/studio?resume=1'+(error ? '&authError='+error : '');
  return new Response(null,{status:303,headers:{...headers,Location:location}});
}
async function finish(db:D1Database, url:URL, s:Session|null, provider:Provider, subject:string) {
  const now=Date.now();
  const failure=()=>provider==='phone' ? fail('This method is linked to an account. Sign in with that method instead.',409) : returnToStudio('linked');
  const response=provider==='phone' ? json({ok:true}) : returnToStudio();
  if(s){
    // Linking requires a current, recently authenticated profile and the exact
    // session that initiated this flow. Never merge based on matching names.
    const r=await db.prepare(
      'INSERT OR IGNORE INTO identities(provider,subject,owner,created) '+
      'SELECT ?,?,sessions.owner,? FROM sessions JOIN accounts USING(owner) '+
      'WHERE digest=? AND expires>? AND sessions.created>?'
    ).bind(provider,subject,now,s.digest,now,now-15*minute).run();
    if(!r.meta.changes) return failure();
  } else {
    const existing=await db.prepare('SELECT owner FROM identities WHERE provider=? AND subject=?')
      .bind(provider,subject).first<string>('owner');
    const token=random();
    await db.prepare('INSERT INTO sessions(digest,owner,provider,subject,created,expires) VALUES(?,?,?,?,?,?)')
      .bind(digest(token), existing ?? crypto.randomUUID(),provider,subject,now,now+(existing ? sessionSeconds*1000 : 15*minute)).run();
    setCookie(response,url,'session',token,sessionSeconds);
  }
  return setCookie(response,url,'flow');
}
async function startFlow(db:D1Database,url:URL,s:Session|null,p:Provider,state:string,verifier:string,nonce:string,res:Response){
  const token=random();
  await db.prepare('INSERT INTO flows(digest,provider,session,state,verifier,nonce,expires) VALUES(?,?,?,?,?,?,?)')
    .bind(digest(token),p,s?.digest ?? '',state,verifier,nonce,Date.now()+flowSeconds*1000).run();
  return setCookie(res,url,'flow',token,flowSeconds);
}

const oauthStart=z.object({provider:z.enum(['google','wechat']),link:z.boolean()}).strict();
const phoneInput=z.object({phone:z.string().max(48),link:z.boolean()});
const sendInput=phoneInput.extend({turnstile:z.string().min(1).max(2048),consent:z.literal(true)}).strict();
const verifyInput=phoneInput.extend({code:z.string().regex(/^\d{4,10}$/)}).strict();
const limitError=()=>fail('Too many requests. Please wait before trying again.',429);
const changed=()=>fail('Sign out and sign in again before connecting another method.',409);

// An independent, short-lived operator session. The allowlist contains
// a keyed Google subject, never a name, email or client-provided account ID.
function adminConfigured(cfg:Config,url:URL){
  return ready(cfg,url) && !!cfg.DB && oauthEnabled(cfg,'google') &&
    /^[a-f0-9]{64}$/.test(cfg.MD_ADMIN_SUBJECT??'');
}
export async function dashboardSession(req:Request,cfg:Config){
  const digest=cookieId(req,'admin');
  if(!digest || !adminConfigured(cfg,new URL(req.url)))return null;
  return resolveAccess(cfg.DB!,digest,cfg.MD_ADMIN_SUBJECT!);
}

export async function adminAuth(req:Request,cfg:Config,path:string){
  const url=new URL(req.url),db=cfg.DB!;
  if(path==='admin/access')return manageAccess(req,db,await dashboardSession(req,cfg));
  if(req.method!=='POST' || !['admin/login','admin/logout'].includes(path))return fail('Not found.',404);
  if(req.headers.get('origin')!==url.origin || !['same-origin',null].includes(req.headers.get('sec-fetch-site')) ||
    req.headers.get('content-type')?.split(';')[0]!=='application/json')return fail('Open the dashboard first.',403);
  if(!adminConfigured(cfg,url))return fail('Admin login is unavailable.',503);
  const input=await read(req,128);
  if(path==='admin/logout'){
    z.object({}).strict().parse(input);
    await db.batch([
      db.prepare("DELETE FROM sessions WHERE provider='admin-google' AND digest=?").bind(cookieId(req,'admin')),
      db.prepare("DELETE FROM flows WHERE provider='admin-google' AND digest=?").bind(cookieId(req,'admin-flow'))
    ]);
    return setCookie(setCookie(new Response(null,{status:204,headers}),url,'admin'),url,'admin-flow');
  }
  const {join}=z.object({join:z.boolean().optional()}).strict().parse(input);
  const bucket=keyed(cfg,'admin-login',req.headers.get('cf-connecting-ip')??'');
  if(!await allow(db,'admin:'+bucket,20,10*minute))return limitError();
  // Request submission must be explicit and tied to the original OAuth flow.
  const token=random(),state=(join?'ops_join_':'ops_')+random(),verifier=random(),nonce=random();
  const location=await authorizeUrl(cfg,'google',url.origin+'/api/auth/callback/google',state,verifier,nonce);
  await db.prepare("INSERT INTO flows(digest,provider,session,state,verifier,nonce,expires) VALUES(?,'admin-google','',?,?,?,?)")
    .bind(digest(token),state,verifier,nonce,Date.now()+flowSeconds*1000).run();
  return setCookie(json({url:location}),url,'admin-flow',token,flowSeconds);
}

async function adminCallback(req:Request,cfg:Config,url:URL,state:string,code:string|null){
  const join=state.startsWith('ops_join_');
  const done=(error?:'expired'|'denied'|'cancelled'|'failed')=>{
    const query=new URLSearchParams();
    if(join)query.set('join','1');
    if(error)query.set('error',error);
    return setCookie(new Response(null,{status:303,headers:{...headers,
      Location:'/admin'+(query.size?'?'+query:'')}}),url,'admin-flow');
  };
  const db=cfg.DB!,flow=cookieId(req,'admin-flow');
  if(!flow || !adminConfigured(cfg,url) || !/^ops_(?:join_)?[a-f0-9]{64}$/.test(state))return done('expired');
  const saved=await db.prepare("DELETE FROM flows WHERE digest=? AND provider='admin-google' AND state=? AND expires>? RETURNING verifier,nonce")
    .bind(flow,state,Date.now()).first<Pick<Flow,'verifier'|'nonce'>>();
  if(!saved)return done('expired');
  if(!code || url.searchParams.has('error'))return done('cancelled');
  try {
    const id=await exchangeCode(cfg,'google',url.origin+'/api/auth/callback/google',code,saved.verifier,saved.nonce);
    const owner=keyed(cfg,'google','accounts.google.com',id)===cfg.MD_ADMIN_SUBJECT;
    const subject=owner ? cfg.MD_ADMIN_SUBJECT! : keyed(cfg,'dashboard-viewer','accounts.google.com',id);
    const now=Date.now(),token=random(),seconds=4*3600;
    const ref=owner ? 'operator' : await viewerReference(db,subject,join,now);
    if(!ref)return done('denied');
    await db.batch([
      db.prepare("DELETE FROM sessions WHERE provider='admin-google' AND digest=?").bind(cookieId(req,'admin')),
      db.prepare("INSERT INTO sessions(digest,owner,provider,subject,created,expires) VALUES(?,?,'admin-google',?,?,?)")
        .bind(digest(token),ref,subject,now,now+seconds*1000)
    ]);
    return setCookie(done(),url,'admin',token,seconds);
  }catch{return done('failed')}
}

export async function auth(req:Request,cfg:Config,path:string,s:Session|null){
  const db=cfg.DB!,url=new URL(req.url);
  if(!ready(cfg,url)) return fail('Sign-in is unavailable.',503);
  const {providers}=methods(cfg,url);
  const callback=(p:OAuthProvider)=>url.origin+'/api/auth/callback/'+p;
  const flow=cookieId(req,'flow');
  const session=s?.digest ?? '';
  if(req.method==='GET' && (path==='auth/callback/google' || path==='auth/callback/wechat')){
    const p=path.endsWith('/google')?'google':'wechat';
    const state=url.searchParams.get('state'),code=url.searchParams.get('code');
    if(p==='google' && state?.startsWith('ops_'))return adminCallback(req,cfg,url,state,code);
    if(!providers.includes(p) || !flow || !state || !/^[a-f0-9]{64}$/.test(state)) return returnToStudio('expired');
    // DELETE RETURNING consumes the state exactly once before code exchange.
    const saved=await db.prepare('DELETE FROM flows WHERE digest=? AND provider=? AND state=? AND session=? AND expires>? RETURNING verifier,nonce,session')
      .bind(flow,p,state,session,Date.now()).first<Flow>();
    if(!saved) return returnToStudio('expired');
    if(!code || url.searchParams.has('error')) return returnToStudio('cancelled');
    try {
      const id=await exchangeCode(cfg,p,callback(p),code,saved.verifier,saved.nonce);
      const subject=keyed(cfg,p,p==='wechat'?cfg.WECHAT_APP_ID!:'accounts.google.com',id);
      return await finish(db,url,s,p,subject);
    } catch { return returnToStudio('failed'); }
  }
  if(req.method!=='POST') return fail('Not found.',404);
  if(req.headers.get('origin')!==url.origin || !['same-origin',null].includes(req.headers.get('sec-fetch-site')) ||
    req.headers.get('content-type')?.split(';')[0]!=='application/json')return fail('Open the studio to sign in.',403);
  if(s && req.headers.get('x-md-account')!==s.owner) return changed();
  if(path==='auth/logout'){
    await db.batch([db.prepare('DELETE FROM sessions WHERE digest=?').bind(session),
      db.prepare('DELETE FROM flows WHERE digest=? OR (session=? AND session<>?)').bind(flow,session,'')]);
    return setCookie(setCookie(json({ok:true}),url,'flow'),url,'session');
  }
  const body=await read(req,4096);
  if(!!s!==body?.link || (s && (Date.now()-s.created>15*minute ||
      !await db.prepare('SELECT 1 FROM accounts WHERE owner=?').bind(s.owner).first())))return changed();
  const ip=req.headers.get('cf-connecting-ip') ?? '';
  const ipKey=keyed(cfg,'ip',ip);
  if(path==='auth/start'){
    const {provider:p}=oauthStart.parse(body);
    if(!providers.includes(p))return fail('This sign-in method is unavailable.',503);
    if(!await allow(db,'oauth:'+ipKey,30,10*minute))return limitError();
    const state=random(),verifier=random(),nonce=random();
    const location=await authorizeUrl(cfg,p,callback(p),state,verifier,nonce);
    return startFlow(db,url,s,p,state,verifier,nonce,json({url:location}));
  }
  if(path!=='auth/send' && path!=='auth/verify') return fail('Not found.',404);
  if(!providers.includes('phone'))return fail('Text verification is unavailable.',503);
  const input=path==='auth/send' ? sendInput.parse(body) : verifyInput.parse(body);
  let phone:string;
  try { phone=normalizePhone(cfg,input.phone) } catch { return fail('Enter a supported mobile number with country code.'); }
  const subject=keyed(cfg,'phone',phone);
  if('turnstile' in input){
    if(!await allow(db,'challenge:'+ipKey,20,10*minute))return limitError();
    if(!await checkHuman(cfg,input.turnstile,ip,url.hostname))return fail('Please complete the security check again.',403);
    const max=Number(cfg.SMS_DAILY_LIMIT ?? 50);
    if(!Number.isSafeInteger(max) || max<1 || !await allow(db,'cooldown:'+subject,1,minute) ||
      !await allow(db,'number:'+subject,5,day) || !await allow(db,'sender:'+ipKey,10,60*minute) ||
      !await allow(db,'daily',max,day)) return limitError();
    await db.prepare('INSERT INTO sms_consent(id,subject,version,created) VALUES(?,?,?,?)')
      .bind(crypto.randomUUID(),subject,'otp-1',Date.now()).run();
    let sid:string;
    try { sid=await sendSms(cfg,phone) } catch { return fail('Could not send a code. Check service availability for your region.',503); }
    return startFlow(db,url,s,'phone',subject,sid,'',json({ok:true}));
  }
  const invalid=()=>fail('Invalid or expired code. Check the number and try again.',400);
  if(!flow)return invalid();
  const saved=await db.prepare(
    "UPDATE flows SET attempts=attempts+1 WHERE digest=? AND provider='phone' AND state=? AND session=? AND expires>? AND attempts<5 RETURNING verifier"
  ).bind(flow,subject,session,Date.now()).first<Flow>();
  if(!saved || !await verifySms(cfg,phone,saved.verifier,input.code))return invalid();
  const consumed=await db.prepare('DELETE FROM flows WHERE digest=? AND expires>?').bind(flow,Date.now()).run();
  if(!consumed.meta.changes)return invalid();
  return finish(db,url,s,'phone',subject);
}
