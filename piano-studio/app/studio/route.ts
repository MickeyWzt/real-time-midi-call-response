import {env} from 'cloudflare:workers';
import page from '../../instrument/studio.html?raw';
export const dynamic = 'force-dynamic';
export function GET() {
  const challenge=env.MD_AUTH==='global' && env.TURNSTILE_SITE_KEY ? ' https://challenges.cloudflare.com' : '';
  const html=env.MD_AUTH==='global' ? page.replace('<body>', '<body data-md-analytics>') : page;
  return new Response(html, {headers:{
    'Content-Type':'text/html; charset=utf-8','Cache-Control':'no-cache',
    'X-Content-Type-Options':'nosniff','Referrer-Policy':'same-origin',
    'Permissions-Policy':'camera=(), microphone=(), geolocation=(), midi=(self)',
    'Content-Security-Policy':`default-src 'self'; frame-ancestors 'none'; frame-src 'self'${challenge}; base-uri 'none'; object-src 'none'; form-action 'self'; script-src 'self' 'wasm-unsafe-eval' blob:${challenge}; style-src 'self' 'unsafe-inline'; connect-src 'self' https: blob:; worker-src 'self' blob:; img-src 'self' data:;`
  }});
}
