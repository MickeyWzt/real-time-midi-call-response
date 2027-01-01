import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {exportJWK, generateKeyPair, SignJWT} from 'jose';
import {authorizeUrl, exchangeCode, oauthEnabled} from '../lib/oauth.ts';

const config = {
  GOOGLE_CLIENT_ID:'test.apps.googleusercontent.com', GOOGLE_CLIENT_SECRET:'test-only-google',
  WECHAT_APP_ID:'wx-test', WECHAT_APP_SECRET:'test-only-wechat',
};
const state = 'a'.repeat(64), verifier = 'b'.repeat(64), nonce = 'c'.repeat(64);
const callback = provider => 'https://studio.example/api/auth/callback/' + provider;
const start = provider => authorizeUrl(config, provider, callback(provider), state, verifier, nonce);
const exchange = provider => exchangeCode(config, provider, callback(provider), 'code/one+use', verifier, nonce);
const failure = {message:'Sign-in could not be verified.'};

test('unconfigured providers and incomplete OAuth flow parameters fail closed', async () => {
  assert.equal(oauthEnabled({...config, GOOGLE_CLIENT_SECRET:''}, 'google'), false);
  assert.equal(oauthEnabled({...config, WECHAT_APP_ID:'  '}, 'wechat'), false);
  assert.equal(oauthEnabled(config, 'other'), false);
  for (const name of ['google','wechat']) {
    assert.equal(oauthEnabled(config, name), true);
    await assert.rejects(authorizeUrl({}, name, callback(name), state, verifier, nonce), failure);
    await assert.rejects(authorizeUrl(config, name, 'http://studio.example', state, verifier, nonce), failure);
    await assert.rejects(authorizeUrl(config, name, callback(name), '', verifier, nonce), failure);
  }
  await assert.rejects(authorizeUrl(config, 'google', callback('google'), state, 'short', nonce), failure);
});

test('Google requests only OpenID, binds the nonce and sends an S256 challenge', async () => {
  const url = new URL(await start('google'));
  assert.equal(url.origin + url.pathname, 'https://accounts.google.com/o/oauth2/v2/auth');
  assert.deepEqual(Object.fromEntries(url.searchParams), {
    redirect_uri:callback('google'), response_type:'code', state, client_id:config.GOOGLE_CLIENT_ID,
    scope:'openid', nonce, prompt:'select_account', code_challenge_method:'S256',
    code_challenge:createHash('sha256').update(verifier).digest('base64url'),
  });
});

test('WeChat uses the website QR scope and returns app-scoped openid only', async t => {
  const url = new URL(await start('wechat'));
  assert.equal(url.origin + url.pathname, 'https://open.weixin.qq.com/connect/qrconnect');
  assert.equal(url.hash, '#wechat_redirect');
  assert.deepEqual(Object.fromEntries(url.searchParams), {
    redirect_uri:callback('wechat'), response_type:'code', state, appid:config.WECHAT_APP_ID, scope:'snsapi_login',
  });
  const token = {openid:'openid_test-1', unionid:'ignore', access_token:'one-use', scope:'snsapi_login'};
  let response = token;
  const fetch = t.mock.method(globalThis, 'fetch', async () => new Response(JSON.stringify(response)));
  assert.equal(await exchange('wechat'), token.openid);
  const [endpoint,request] = fetch.mock.calls[0].arguments;
  assert.equal(endpoint, 'https://api.weixin.qq.com/sns/oauth2/access_token');
  assert.equal(request.method, 'POST');
  assert.equal(request.redirect, 'manual');
  assert.deepEqual(Object.fromEntries(request.body), {
    grant_type:'authorization_code', code:'code/one+use', appid:config.WECHAT_APP_ID, secret:config.WECHAT_APP_SECRET,
  });
  for (const invalid of [
    {errcode:40029, errmsg:'sensitive text'}, {openid:''}, {openid:'bad id'}, {scope:'snsapi_base'}, {access_token:null},
  ]) {
    response = {...token, ...invalid};
    await assert.rejects(exchange('wechat'), failure);
  }
});

test('Google verifies the signed ID token against provider keys and the original sign-in', async t => {
  const {privateKey, publicKey} = await generateKeyPair('RS256');
  const keys = [{...await exportJWK(publicKey), kid:'mock', alg:'RS256'}];
  const now = Math.floor(Date.now()/1000);
  const claims = {
    iss:'https://accounts.google.com', aud:config.GOOGLE_CLIENT_ID, sub:'12345',
    iat:now, exp:now+600, nonce, email:'ignore@example.invalid',
  };
  const sign = (extra, key = privateKey) => new SignJWT({...claims,...extra})
    .setProtectedHeader({alg:'RS256',kid:'mock'}).sign(key);
  let token = await sign({});
  const fetch = t.mock.method(globalThis, 'fetch', async url => {
    if (String(url) === 'https://www.googleapis.com/oauth2/v3/certs') return Response.json({keys});
    if (String(url) === 'https://oauth2.googleapis.com/token') return Response.json({id_token:token});
    throw Error('Unexpected URL');
  });
  assert.equal(await exchange('google'), claims.sub);
  const [endpoint,request] = fetch.mock.calls[0].arguments;
  assert.equal(endpoint, 'https://oauth2.googleapis.com/token');
  assert.equal(request.redirect, 'manual');
  assert.equal(request.method, 'POST');
  assert.deepEqual(Object.fromEntries(request.body), {
    grant_type:'authorization_code', code:'code/one+use', client_id:config.GOOGLE_CLIENT_ID,
    client_secret:config.GOOGLE_CLIENT_SECRET, redirect_uri:callback('google'), code_verifier:verifier,
  });
  for (const invalid of [
    {iss:'https://other.example'}, {aud:'other'}, {azp:'other'}, {aud:[claims.aud,'other']},
    {exp:now-1}, {exp:undefined}, {iat:now-7200}, {nonce:'other'}, {nonce:undefined}, {sub:''},
  ]) {
    token = await sign(invalid);
    await assert.rejects(exchange('google'), failure);
  }
  token = await sign({}, (await generateKeyPair('RS256')).privateKey);
  await assert.rejects(exchange('google'), failure);
});

test('network errors and upstream responses never escape either adapter', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', async () => {throw Error('sensitive details')});
  for (const name of ['google','wechat']) await assert.rejects(exchange(name), failure);
  fetch.mock.mockImplementation(async () => new Response('sensitive details', {status:500}));
  for (const name of ['google','wechat']) await assert.rejects(exchange(name), failure);
});
