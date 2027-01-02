import {env} from 'cloudflare:workers';
import {getChatGPTUser,chatGPTSignInPath,chatGPTSignOutPath} from '../../chatgpt-auth';
import {encodeMidi} from '../../../lib/midi.mjs';
import {z} from 'zod';
export const dynamic='force-dynamic';

import {headers,json,fail,read} from '../../../lib/http';
import {adminAuth, auth, getSession, methods, register, removeAccount} from '../../../lib/auth';
import {overview,recordMetric} from '../../../lib/analytics';
const clean=(limit:number)=>z.string().trim().min(1).max(limit).regex(/^[^\x00-\x1F\x7F\u202A-\u202E\u2066-\u2069]+$/);
const title=clean(80), alias=clean(32), uuid=z.string().uuid();
const ms=z.number().int().min(0).max(1800000);
const data=z.object({
  bpm:z.number().int().min(40).max(220),
  variant:z.enum(['peer','original','jazz','crd']),
  timbre:z.enum(['piano','musicbox','epiano']),
  level:z.number().int().min(0).max(100),
  delay:z.union([z.literal(0),z.literal(400),z.literal(750),z.literal(1200)]),
  notes:z.array(z.object({p:z.number().int().min(0).max(127),v:z.number().int().min(1).max(127),t:ms,d:ms.min(1),ai:z.boolean()}).strict()).min(1).max(20000),
  pedals:z.array(z.object({t:ms,down:z.boolean()}).strict()).max(4000),
}).strict();
const incoming=z.object({id:uuid,title,take:data}).strict();
const meta='id,title,created,duration,bpm,variant,human,ai,starred';
const maxBody=1350000;
const maxWorks=100;

async function api(req:Request){
  const url=new URL(req.url),path=url.pathname.replace(/\/$/,'').slice(5),method=req.method;
  const db=env.DB;
  if(!db)return fail('Library unavailable. Keep your draft or download MIDI.',503);
  if(path==='metrics')return recordMetric(req,env);
  if(path==='admin/overview')return overview(req,env);
  if(path.startsWith('admin/'))return adminAuth(req,env,path);
  // Sites is opt-in and requires a trusted dispatch proxy. An independent
  // Worker never accepts identity from a visitor-provided HTTP header.
  const sites=env.MD_AUTH==='sites';
  const session=sites ? null : await getSession(req,env);
  if(!sites && path.startsWith('auth/'))return auth(req,env,path,session);
  const user=sites ? await getChatGPTUser() : null;
  const info=sites ? {signIn:chatGPTSignInPath('/studio?resume=1')} : methods(env,url);
  const owner=user?.userId ?? session?.owner;
  if(!owner)return path==='session'&&method==='GET'?json({signedIn:false,...info}):fail('Please sign in again.',401);
  const profile=await db.prepare('SELECT alias,created FROM accounts WHERE owner=?').bind(owner).first();
  if(path==='session'&&method==='GET'){
    const identity=user ? {email:user.email,signOut:chatGPTSignOutPath('/')} : {
      provider:session!.provider,
      linked:(await db.prepare('SELECT provider FROM identities WHERE owner=? ORDER BY provider').bind(owner).all<{provider:string}>()).results.map(i=>i.provider)
    };
    return json({signedIn:true,...info,...identity,scope:owner,profile});
  }
  // This guard detects an account switch. Access always comes from the session.
  if(req.headers.get('x-md-account')!==owner)return fail('Account changed. Reopen your library.',409);
  if(method!=='GET'){
    const origin=req.headers.get('origin');
    if(((!sites || origin) && origin!==url.origin) || !['same-origin','none',null].includes(req.headers.get('sec-fetch-site')) ||
      req.headers.get('content-type')?.split(';')[0]!=='application/json')return fail('Open the studio to make changes.',403);
  }
  if(path==='account'&&method==='POST'){
    const body=z.object({alias,accept:z.literal(true)}).strict().parse(await read(req,1024));
    if(session)return register(db,session,body.alias);
    await db.prepare('INSERT INTO accounts(owner,alias,created) VALUES(?,?,?) ON CONFLICT(owner) DO NOTHING').bind(owner,body.alias,Date.now()).run();
    return json({ok:true},201);
  }
  if(!profile)return fail('Create your Music Dialogue account first.',403);
  if(path==='account'&&method==='PATCH'){
    const body=z.object({alias}).strict().parse(await read(req,1024));
    await db.prepare('UPDATE accounts SET alias=? WHERE owner=?').bind(body.alias,owner).run();
    return json({ok:true});
  }
  if(path==='account'&&method==='DELETE'){
    z.object({confirm:z.literal('DELETE')}).strict().parse(await read(req,256));
    if(session)return removeAccount(db,session,url);
    await db.batch([db.prepare('DELETE FROM works WHERE owner=?').bind(owner),db.prepare('DELETE FROM accounts WHERE owner=?').bind(owner)]);
    return json({ok:true});
  }
  if(path==='works'&&method==='GET'){
    const rows=await db.prepare('SELECT '+meta+' FROM works WHERE owner=? ORDER BY starred DESC, created DESC LIMIT 100').bind(owner).all();
    return json({works:rows.results,limit:maxWorks});
  }
  if(path==='works'&&method==='POST'){
    const input=await read(req,maxBody);
    if(!Array.isArray(input?.take?.notes)||input.take.notes.length>20000||!Array.isArray(input.take.pedals)||input.take.pedals.length>4000)
      return fail('A take can contain up to 20,000 notes and 4,000 pedal changes.',413);
    const {id,title,take}=incoming.parse(input);
    let duration=0,ai=0;
    for(const n of take.notes){duration=Math.max(duration,n.t+n.d);if(n.ai)ai++;}
    for(const p of take.pedals)duration=Math.max(duration,p.t);
    if(duration>1800000)return fail('A take can be up to 30 minutes.',413);
    const serialized=JSON.stringify(take),bytes=encodeMidi(take);
    const result=await db.prepare(
      'INSERT INTO works(owner,id,title,created,duration,bpm,variant,human,ai,take,midi) '+
      'SELECT ?,?,?,?,?,?,?,?,?,?,? WHERE (SELECT COUNT(*) FROM works WHERE owner=?)<? ON CONFLICT(owner,id) DO NOTHING'
    ).bind(owner,id,title,Date.now(),duration,take.bpm,take.variant,take.notes.length-ai,ai,serialized,bytes.buffer,owner,maxWorks).run();
    if(!result.meta.changes){
      const old=await db.prepare('SELECT title,take FROM works WHERE owner=? AND id=?').bind(owner,id).first();
      if(!old)return fail('Your library is full. Download or delete an old take first.',409);
      if(old.title!==title||old.take!==serialized)return fail('That save already exists. Try a new copy.',409);
    }
    return json({id},result.meta.changes?201:200);
  }
  const [,id,download]=/^works\/([a-f0-9-]+)(\/midi)?$/i.exec(path)??[];
  if(!uuid.safeParse(id).success)return fail('Not found.',404);
  const filter=' WHERE owner=? AND id=?';
  if(download&&method==='GET'){
    const buffer=await db.prepare('SELECT midi FROM works'+filter).bind(owner,id).first<ArrayBuffer>('midi');
    if(!buffer)return fail('Not found.',404);
    return new Response(new Uint8Array(buffer),{headers:{...headers,'Content-Type':'audio/midi','Content-Disposition':'attachment; filename="Music-Dialogue.mid"'}});
  }
  if(download)return fail('Not found.',404);
  if(method==='GET'){
    const item=await db.prepare('SELECT '+meta+',take FROM works'+filter).bind(owner,id).first();
    return item?json({...item,take:JSON.parse(String(item.take))}):fail('Not found.',404);
  }
  if(method==='PATCH'){
    const body=z.union([z.object({title}).strict(),z.object({starred:z.boolean()}).strict()]).parse(await read(req,2048));
    const [field,value]='title' in body?['title',body.title]:['starred',Number(body.starred)];
    const r=await db.prepare('UPDATE works SET '+field+'=?'+filter).bind(value,owner,id).run();
    return r.meta.changes?json({ok:true}):fail('Not found.',404);
  }
  if(method==='DELETE'){
    await z.object({confirm:z.literal(true)}).strict().parseAsync(await read(req,256));
    const r=await db.prepare('DELETE FROM works'+filter).bind(owner,id).run();
    return r.meta.changes?json({ok:true}):fail('Not found.',404);
  }
  return fail('Not found.',404);
}
async function handle(request:Request){
  try{return await api(request)}
  catch(e){
    if(e instanceof z.ZodError||e instanceof SyntaxError)return fail(new URL(request.url).pathname.startsWith('/api/auth/')?'Check your sign-in details.':'Check your name or performance data.');
    if(e instanceof RangeError)return fail('Recording too large. Download it locally.',413);
    return fail('Library unavailable. Keep your draft and try again.',503);
  }
}
export {handle as GET,handle as POST,handle as PATCH,handle as DELETE};
