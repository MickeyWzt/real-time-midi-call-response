// Generate only non-secret deployment metadata beside the bundled Worker.
// Credentials are uploaded to Cloudflare separately. Never put them in vars.
import {readFile,writeFile} from 'node:fs/promises';
const server=new URL('../dist/server/',import.meta.url);
const cfg=JSON.parse(await readFile(new URL('wrangler.json',server),'utf8'));
const {MD_ORIGIN,MD_DB_ID,MD_WORKER_NAME='music-dialogue-studio',MD_DB_NAME='music-dialogue-global',
  SMS_DAILY_LIMIT='50',SMS_COUNTRIES=''}=process.env;
if(!MD_ORIGIN || new URL(MD_ORIGIN).origin!==MD_ORIGIN || !MD_ORIGIN.startsWith('https://'))
  throw Error('Set MD_ORIGIN to your exact https origin without a trailing slash.');
if(!/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i.test(MD_DB_ID||'') ||
   MD_DB_ID==='00000000-0000-4000-8000-000000000000')throw Error('Set MD_DB_ID to the independent D1 database UUID.');
if(![MD_WORKER_NAME,MD_DB_NAME].every(n=>/^[a-z0-9][a-z0-9-]{0,61}$/.test(n)))throw Error('Invalid Worker or database name.');
if(!/^[1-9]\d{0,5}$/.test(SMS_DAILY_LIMIT))throw Error('Invalid SMS_DAILY_LIMIT.');
Object.assign(cfg,{
  name:MD_WORKER_NAME, topLevelName:MD_WORKER_NAME,
  vars:{MD_AUTH:'global',MD_ORIGIN,SMS_DAILY_LIMIT,SMS_COUNTRIES},
  d1_databases:[{binding:'DB',database_name:MD_DB_NAME,database_id:MD_DB_ID,migrations_dir:'../../drizzle'}],
  triggers:{crons:['17 * * * *']},
  observability:{enabled:false}, preview_urls:false,
});
await writeFile(new URL('global.json',server),JSON.stringify(cfg,null,2)+'\n');
console.log('Deployment config generated for '+MD_WORKER_NAME+'. Registered callbacks:');
for(const provider of ['google','wechat'])console.log(MD_ORIGIN+'/api/auth/callback/'+provider);
