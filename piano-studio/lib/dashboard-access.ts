import {randomBytes} from 'node:crypto';
import {z} from 'zod';
import {fail,headers,json,read} from './http';

export const pendingLifetime=24*60*60*1000;
type Row={code:string; requested:number; approved:number|null; label:string|null};
type Access={role:'owner'}|{role:'viewer'}|{role:'pending';code:string;requested:number;expires:number};

// A reference number is only used to match two views of the same request.
// The Google identifier and session cookie are never shown to either party.
export async function viewerReference(db:D1Database,subject:string,join:boolean,now:number) {
  if(join){
    const code=randomBytes(6).toString('hex').toUpperCase().match(/.{4}/g)!.join('-');
    // A retry from the same identity neither extends the pending window nor
    // replaces an active grant. A resubmission after expiry gets a new code.
    await db.prepare('INSERT INTO dashboard_access(subject,code,requested) VALUES(?,?,?) '+
      'ON CONFLICT(subject) DO UPDATE SET code=excluded.code, requested=excluded.requested, label=NULL '+
      'WHERE approved IS NULL AND requested<=?').bind(subject,code,now,now-pendingLifetime).run();
  }
  return db.prepare('SELECT code FROM dashboard_access WHERE subject=? AND '+
    '(approved IS NOT NULL OR (?=1 AND requested>?))')
    .bind(subject,join?1:0,now-pendingLifetime).first<string>('code');
}

export async function resolveAccess(db:D1Database,session:string,operator:string):Promise<Access|null>{
  const now=Date.now();
  // Bind each viewer session to both the verified subject and the exact
  // grant. A previously revoked session cannot follow a later reapproval.
  const row=await db.prepare(
    "SELECT (s.owner='operator' AND s.subject=?) AS isOwner,a.code,a.requested,a.approved "+
    'FROM sessions s LEFT JOIN dashboard_access a ON a.subject=s.subject AND a.code=s.owner '+
    "WHERE s.digest=? AND s.provider='admin-google' AND s.expires>?"
  ).bind(operator,session,now).first<{isOwner:number;code:string|null;requested:number;approved:number|null}>();
  if(!row)return null;
  if(row.isOwner)return {role:'owner'};
  if(!row.code)return null;
  if(row.approved!==null)return {role:'viewer'};
  const expires=row.requested+pendingLifetime;
  return expires>now ? {role:'pending',code:row.code,requested:row.requested,expires} : null;
}

const code=z.string().regex(/^[A-F0-9]{4}(?:-[A-F0-9]{4}){2}$/);
const label=z.string().trim().min(1).max(32).regex(/^[^\x00-\x1F\x7F\u202A-\u202E\u2066-\u2069]+$/);
const change=z.discriminatedUnion('action',[
  z.object({action:z.literal('approve'),code,label}).strict(),
  z.object({action:z.literal('deny'),code}).strict(),
  z.object({action:z.literal('revoke'),code}).strict()
]);

export async function manageAccess(req:Request,db:D1Database,access:Access|null){
  if(!access)return fail('Sign in first.',401);
  const now=Date.now(),cutoff=now-pendingLifetime;
  if(req.method==='GET'){
    if(access.role!=='owner')return json(access);
    const rows=await db.prepare('SELECT code,requested,approved,label FROM dashboard_access '+
      'WHERE approved IS NOT NULL OR requested>? ORDER BY (approved IS NULL) DESC,requested DESC')
      .bind(cutoff).all<Row>();
    const members=rows.results.map(row=>({...row,expires:row.approved===null?row.requested+pendingLifetime:null}));
    return json({role:'owner',members});
  }
  if(req.method!=='POST')return fail('Not found.',404);
  if(access.role!=='owner'||req.headers.get('origin')!==new URL(req.url).origin||
    !['same-origin',null].includes(req.headers.get('sec-fetch-site'))||
    req.headers.get('content-type')?.split(';')[0]!=='application/json')return fail('Owner approval required.',403);
  const parsed=change.safeParse(await read(req,512));
  if(!parsed.success)return fail('Check the request number and name.',400);
  const body=parsed.data;
  let updated:D1Result;
  if(body.action==='approve'){
    updated=await db.prepare('UPDATE dashboard_access SET approved=?,label=? '+
      'WHERE code=? AND approved IS NULL AND requested>?').bind(now,body.label,body.code,cutoff).run();
  }else{
    // A stale denial cannot revoke a previously approved grant or vice versa.
    const check=body.action==='deny'?'approved IS NULL AND requested>?':'approved IS NOT NULL';
    const args=body.action==='deny'?[body.code,cutoff]:[body.code];
    const result=await db.batch([
      db.prepare("DELETE FROM sessions WHERE provider='admin-google' AND owner IN "+
        "(SELECT code FROM dashboard_access WHERE code=? AND "+check+")").bind(...args),
      db.prepare('DELETE FROM dashboard_access WHERE code=? AND '+check).bind(...args)
    ]);
    updated=result[1];
  }
  if(!updated.meta.changes)return fail('Request expired or changed. Refresh the list.',409);
  return new Response(null,{status:204,headers});
}
