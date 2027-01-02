import {env} from 'cloudflare:workers';
import page from '../../instrument/admin.html?raw';
import {headers} from '../../lib/http';
export const dynamic='force-dynamic';

// The public shell has no data. Each read checks the current dashboard role.
export function GET(){
  if(env.MD_AUTH!=='global')return new Response(null,{status:404,headers});
  return new Response(page,{headers:{
    ...headers,'Content-Type':'text/html; charset=utf-8',
    'X-Robots-Tag':'noindex, nofollow, noarchive',
    'X-Frame-Options':'DENY',
    'Permissions-Policy':'camera=(), microphone=(), geolocation=(), midi=()',
    'Content-Security-Policy':"default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:;",
  }});
}
