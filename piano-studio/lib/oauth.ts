import {base64url, createRemoteJWKSet, jwtVerify} from 'jose';

export type OAuthConfig = {
  GOOGLE_CLIENT_ID?:string;
  GOOGLE_CLIENT_SECRET?:string;
  WECHAT_APP_ID?:string;
  WECHAT_APP_SECRET?:string;
};
export type OAuthProvider = 'google' | 'wechat';

const googleKeys = createRemoteJWKSet(new URL('https://www.googleapis.com/oauth2/v3/certs'));
const failure = () => new Error('Sign-in could not be verified.');

export function oauthEnabled(config:OAuthConfig, provider:OAuthProvider):boolean {
  if (provider === 'google') return !!(config.GOOGLE_CLIENT_ID?.trim() && config.GOOGLE_CLIENT_SECRET?.trim());
  if (provider === 'wechat') return !!(config.WECHAT_APP_ID?.trim() && config.WECHAT_APP_SECRET?.trim());
  return false;
}

function checkFlow(config:OAuthConfig, provider:OAuthProvider, callback:string, verifier:string, nonce:string) {
  if (!oauthEnabled(config, provider) || !URL.canParse(callback)) throw failure();
  const url = new URL(callback);
  const local = url.protocol === 'http:' && ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
  if ((!local && url.protocol !== 'https:') || url.hash || url.username || url.password) throw failure();
  if (provider === 'google' &&
      (!/^[A-Za-z0-9._~-]{43,128}$/.test(verifier) || !/^[A-Za-z0-9_-]{32,128}$/.test(nonce))) throw failure();
}

// The caller supplies a fixed, registered callback URL and one-use flow values.
export async function authorizeUrl(
  config:OAuthConfig, provider:OAuthProvider, callback:string, state:string, verifier:string, nonce:string,
):Promise<string> {
  checkFlow(config, provider, callback, verifier, nonce);
  if (!/^[A-Za-z0-9_-]{32,128}$/.test(state)) throw failure();
  const common = {redirect_uri:callback, response_type:'code', state};
  if (provider === 'wechat') {
    const params = new URLSearchParams({...common, appid:config.WECHAT_APP_ID!, scope:'snsapi_login'});
    return 'https://open.weixin.qq.com/connect/qrconnect?' + params + '#wechat_redirect';
  }
  const challenge = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(verifier));
  const params = new URLSearchParams({
    ...common, client_id:config.GOOGLE_CLIENT_ID!, scope:'openid', nonce, prompt:'select_account',
    code_challenge_method:'S256', code_challenge:base64url.encode(new Uint8Array(challenge)),
  });
  return 'https://accounts.google.com/o/oauth2/v2/auth?' + params;
}

async function postToken(url:string, params:Record<string, string>) {
  // WeChat can serve JSON as text/plain. Both providers accept form-encoded
  // credentials, which keeps secrets and codes out of request URLs.
  const response = await fetch(url, {
    method:'POST', body:new URLSearchParams(params), redirect:'manual',
    headers:{'Content-Type':'application/x-www-form-urlencoded', Accept:'application/json'},
    signal:AbortSignal.timeout(8000),
  });
  if (!response.ok) throw failure();
  const data:unknown = await response.json();
  if (!data || typeof data !== 'object' || 'error' in data ||
      ('errcode' in data && data.errcode !== 0)) throw failure();
  return data as Record<string, unknown>;
}

// Consume and validate browser-bound state before calling this function.
// Only a provider subject leaves the adapter. Never store or log tokens.
export async function exchangeCode(
  config:OAuthConfig, provider:OAuthProvider, callback:string, code:string, verifier:string, nonce:string,
):Promise<string> {
  try {
    checkFlow(config, provider, callback, verifier, nonce);
    if (!/^[\x21-\x7e]{1,2048}$/.test(code)) throw failure();
    const common = {grant_type:'authorization_code', code};
    if (provider === 'wechat') {
      const token = await postToken('https://api.weixin.qq.com/sns/oauth2/access_token', {
        ...common, appid:config.WECHAT_APP_ID!, secret:config.WECHAT_APP_SECRET!,
      });
      if (typeof token.access_token !== 'string' || !token.access_token.trim() ||
          typeof token.openid !== 'string' || !/^[A-Za-z0-9_-]{1,128}$/.test(token.openid)) throw failure();
      if (token.scope !== undefined &&
          (typeof token.scope !== 'string' || !token.scope.split(/[,\s]+/).includes('snsapi_login'))) throw failure();
      return token.openid;
    }

    const client = config.GOOGLE_CLIENT_ID!;
    const token = await postToken('https://oauth2.googleapis.com/token', {
      ...common, client_id:client, client_secret:config.GOOGLE_CLIENT_SECRET!,
      redirect_uri:callback, code_verifier:verifier,
    });
    if (typeof token.id_token !== 'string') throw failure();
    const {payload} = await jwtVerify(token.id_token, googleKeys, {
      algorithms:['RS256'], issuer:['https://accounts.google.com', 'accounts.google.com'],
      audience:client, requiredClaims:['sub','exp','iat','nonce'], maxTokenAge:600,
    });
    if (payload.nonce !== nonce || (payload.azp !== undefined && payload.azp !== client) ||
        (Array.isArray(payload.aud) && payload.aud.length !== 1) ||
        typeof payload.sub !== 'string' || !/^[\x21-\x7e]{1,255}$/.test(payload.sub)) throw failure();
    return payload.sub;
  } catch {
    // Some provider and JWT errors include claim values or upstream responses.
    throw failure();
  }
}
