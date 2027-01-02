import {createHmac} from 'node:crypto';
import {z} from 'zod';
import {allow,dashboardSession} from './auth';
import {fail,headers,json,read} from './http';

const DAY=86400000;
const dayOf=(time:number)=>Math.floor(time/DAY);
const date=(day:number)=>new Date(day*DAY).toISOString().slice(0,10);
const events=['visit','studio','play','download','complete','ready','attempt','reply','error'] as const;
const payload=z.object({
  visitor:z.string().regex(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/),
  event:z.enum(events)
}).strict();
const flags=events.map((name,i)=>({name,mask:1<<i}));
const hash=(cfg:Cloudflare.Env,type:string,value:string)=>createHmac('sha256',cfg.MD_IDENTITY_KEY!)
  .update(JSON.stringify(['analytics-v1',type,value])).digest('hex');
const accepted=()=>new Response(null,{status:204,headers});

// Do not tie the country to an account, a browser ID, or an event.
// Only use the edge's country metadata, never a client-supplied header.
export async function recordView(db:D1Database,req:Request){
  const region=req.cf?.country;
  const country=typeof region==='string' && /^[A-Z]{2}$/.test(region) ? region : 'XX';
  await db.prepare('INSERT INTO analytics_views(day,country,views) VALUES(?,?,1) '+
    'ON CONFLICT(day,country) DO UPDATE SET views=views+1')
    .bind(dayOf(Date.now()),country).run();
}

export async function recordMetric(req:Request,cfg:Cloudflare.Env){
  const url=new URL(req.url);
  if(req.method!=='POST'||cfg.MD_AUTH!=='global'||!cfg.DB||!cfg.MD_IDENTITY_KEY)return fail('Not found.',404);
  if(cfg.MD_ORIGIN!==url.origin || req.headers.get('origin')!==url.origin ||
    !['same-origin',null].includes(req.headers.get('sec-fetch-site')) ||
    req.headers.get('content-type')?.split(';')[0]!=='application/json')return fail('Use the studio.',403);
  if(req.headers.get('sec-gpc')==='1'||req.headers.get('dnt')==='1')return accepted();
  const input=payload.safeParse(await read(req,256));
  if(!input.success)return fail('Invalid event.',400);
  const db=cfg.DB;
  const bucket=hash(cfg,'limit',req.headers.get('cf-connecting-ip')??'');
  if(!await allow(db,'metrics:'+bucket,600,600000))return fail('Please wait.',429);
  const visitor=hash(cfg,'browser',input.data.visitor);
  const mask=1<<events.indexOf(input.data.event);
  // OR makes retries, reloads and simultaneous tabs idempotent for each UTC day.
  await db.prepare('INSERT INTO analytics_daily(day,visitor,flags) VALUES(?,?,?) '+
    'ON CONFLICT(day,visitor) DO UPDATE SET flags=flags | excluded.flags WHERE (flags & excluded.flags)=0')
    .bind(dayOf(Date.now()),visitor,mask).run();
  return accepted();
}

export async function clearOldMetrics(db:D1Database){
  const today=dayOf(Date.now());
  await db.batch([
    db.prepare('DELETE FROM analytics_daily WHERE day<?').bind(today-34),
    db.prepare('DELETE FROM analytics_views WHERE day<?').bind(today-89)
  ]);
}

// Only fixed, internal field names enter the SQL. Count the intersection of
// starts and completions to avoid crediting an unmatched completion.
const group=(mask:number,name:string)=>'MAX((flags & '+mask+') != 0) AS '+name;
const sum=(name:string)=>'COALESCE(SUM('+name+'),0) AS '+name;
const rolled=flags.map(({name,mask})=>group(mask,name)).join(',');
const perDay=flags.map(({name,mask})=>'SUM((flags & '+mask+') != 0) AS '+name).join(',');
const byBrowser=events.map(sum).concat([
  'COALESCE(SUM(download * complete),0) AS finished','COALESCE(SUM(attempt * reply),0) AS answered'
]).join(',');

type Row=Record<string,number>;
export async function overview(req:Request,cfg:Cloudflare.Env){
  if(req.method!=='GET')return fail('Not found.',404);
  const access=await dashboardSession(req,cfg);
  if(!access || access.role==='pending')return fail('Dashboard access required.',401);
  const param=new URL(req.url).searchParams.get('days')??'7';
  if(!['1','7','30'].includes(param))return fail('Select 1, 7 or 30 days.',400);
  const days=Number(param),asOf=Date.now(),today=dayOf(asOf),start=today-days+1;
  const db=cfg.DB!;
  const [counts,accounts,views,regions,daily,unique,retained]=await db.batch<Row>([
    db.prepare('SELECT (SELECT COUNT(*) FROM accounts) AS accounts, (SELECT COUNT(*) FROM works) AS works,'+
      ' (SELECT MIN(day) FROM (SELECT MIN(day) AS day FROM analytics_views UNION ALL SELECT MIN(day) FROM analytics_daily)) AS since'),
    db.prepare('SELECT CAST(created/? AS INTEGER) AS day,COUNT(*) AS signups FROM accounts WHERE created>=? AND created<=? GROUP BY day')
      .bind(DAY,start*DAY,asOf),
    db.prepare('SELECT day,SUM(views) AS views FROM analytics_views WHERE day BETWEEN ? AND ? GROUP BY day').bind(start,today),
    db.prepare('SELECT country,SUM(views) AS views FROM analytics_views WHERE day BETWEEN ? AND ? GROUP BY country ORDER BY views DESC,country')
      .bind(start,today),
    db.prepare('SELECT day,'+perDay+' FROM analytics_daily WHERE day BETWEEN ? AND ? GROUP BY day').bind(start,today),
    db.prepare('WITH period AS (SELECT visitor,'+rolled+' FROM analytics_daily WHERE day BETWEEN ? AND ? GROUP BY visitor) '+
      'SELECT '+byBrowser+' FROM period').bind(start,today),
    db.prepare('WITH cohort AS (SELECT visitor,MIN(day) AS first_day FROM analytics_daily WHERE day>=? AND (flags&1)!=0 GROUP BY visitor '+
      'HAVING first_day BETWEEN ? AND ?) SELECT COUNT(*) AS eligible,COUNT(d.visitor) AS returned FROM cohort c '+
      'LEFT JOIN analytics_daily d ON d.visitor=c.visitor AND d.day=c.first_day+1 AND (d.flags&1)!=0')
      .bind(today-34,start,today-2),
  ]);
  const series=Array.from({length:days},(_,index)=>({
    ...Object.fromEntries(events.map(name=>[name,0])),date:date(start+index),views:0,signups:0
  }));
  for(const table of [accounts,views,daily]){
    for(const {day,...values} of table.results)Object.assign(series[day-start],values);
  }
  const {since,...current}=counts.results[0];
  const totals={...unique.results[0],
    views:series.reduce((n,x)=>n+x.views,0),signups:series.reduce((n,x)=>n+x.signups,0)};
  return json({role:access.role,asOf,days,...current,since:since==null?null:date(since),totals,series,
    countries:regions.results,retention:retained.results[0]});
}
