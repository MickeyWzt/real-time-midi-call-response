import {test} from 'node:test';
import assert from 'node:assert/strict';
import {checkHuman, normalizePhone, sendSms, smsEnabled, verifySms} from '../lib/sms.ts';

const config = {
  TWILIO_ACCOUNT_SID: 'AC' + 'a'.repeat(32),
  TWILIO_AUTH_TOKEN: 'mock-token',
  TWILIO_VERIFY_SERVICE_SID: 'VA' + 'b'.repeat(32),
  TURNSTILE_SITE_KEY: 'mock-widget',
  TURNSTILE_SECRET_KEY: 'mock-secret',
};
const phone = '+14155550123';
const sid = 'VE' + 'c'.repeat(32);
const verification = {
  account_sid: config.TWILIO_ACCOUNT_SID, service_sid: config.TWILIO_VERIFY_SERVICE_SID,
  sid, to: phone, channel: 'sms', status: 'pending',
};
const hostname = 'music.example';
const ip = '192.0.2.3';
const human = {success: true, action: 'sms', hostname};
const mock = (t, data) => t.mock.method(globalThis, 'fetch', async () => Response.json(data));

test('SMS requires valid identifiers and a complete configuration', () => {
  assert.equal(smsEnabled(config), true);
  for (const key of Object.keys(config)) assert.equal(smsEnabled({...config, [key]: ' '}), false);
  for (const overrides of [
    {TWILIO_ACCOUNT_SID: 'AC-short'}, {TWILIO_VERIFY_SERVICE_SID: 'VA-invalid'},
    {TURNSTILE_SITE_KEY: '1x00000000000000000000AA'},
    {TURNSTILE_SECRET_KEY: '1x0000000000000000000000000000000AA'},
    {SMS_COUNTRIES: 'US,XX'},
  ]) assert.equal(smsEnabled({...config, ...overrides}), false);
});

test('normalizes international mobile formats and enforces territory permissions', () => {
  assert.equal(normalizePhone(config, ' +1 (415) 555-0123 '), phone);
  assert.equal(normalizePhone(config, '+86 138 0013 8000'), '+8613800138000');
  assert.equal(normalizePhone(config, '+44 7300 123456'), '+447300123456');
  assert.equal(normalizePhone(config, '+81 90 1234 5678'), '+819012345678');
  const restricted = {...config, SMS_COUNTRIES: 'us, hk'};
  assert.equal(smsEnabled(restricted), true);
  assert.equal(normalizePhone(restricted, phone), phone);
  assert.equal(normalizePhone(restricted, '+852 5123 4567'), '+85251234567');
  // A country allowlist must distinguish territories sharing the +1 prefix.
  assert.throws(() => normalizePhone(restricted, '+1 416 555 0173'));
  for (const number of ['4155550123', '+000', '+123', '+18005550123', '+442079460958',
    '+80012345678', 'call ' + phone, phone + ' ext 55', phone + ';5', phone + '1'.repeat(50)]) {
    assert.throws(() => normalizePhone(config, number), /supported mobile number/);
  }
});

test('Turnstile verifies each fresh token for the expected action and host', async t => {
  const f = mock(t, human);
  const verify = (token = 'mock-challenge') => checkHuman(config, token, ip, hostname);
  for (const token of ['', ' '.repeat(10), 'a'.repeat(2049)]) assert.equal(await verify(token), false);
  assert.equal(f.mock.callCount(), 0);
  assert.equal(await verify(), true);
  const [url, options] = f.mock.calls[0].arguments;
  assert.equal(url, 'https://challenges.cloudflare.com/turnstile/v0/siteverify');
  assert.equal(options.method, 'POST');
  assert.equal(options.redirect, 'manual');
  assert.deepEqual(JSON.parse(options.body), {
    response: 'mock-challenge', secret: config.TURNSTILE_SECRET_KEY, remoteip: ip,
  });
  for (const fields of [{success: false}, {success: 'true'}, {action: 'other'}, {hostname: 'other.example'}]) {
    f.mock.mockImplementation(async () => Response.json({...human, ...fields}));
    assert.equal(await verify(), false);
  }
  f.mock.mockImplementation(async () => Response.json(human, {status: 503}));
  assert.equal(await verify(), false);
  f.mock.mockImplementation(async () => { throw new Error('Network unavailable'); });
  assert.equal(await verify(), false);
});

test('Verify uses form requests, the server-issued SID and leading zeros in codes', async t => {
  const f = mock(t, verification);
  const base = 'https://verify.twilio.com/v2/Services/' + config.TWILIO_VERIFY_SERVICE_SID;
  assert.equal(await sendSms(config, phone), sid);
  f.mock.mockImplementation(async () => Response.json({...verification, status: 'approved'}));
  assert.equal(await verifySms(config, phone, sid, '000123'), true);
  assert.equal(f.mock.callCount(), 2);
  for (const [i, call] of f.mock.calls.entries()) {
    const [url, options] = call.arguments;
    assert.equal(url, base + (i ? '/VerificationCheck' : '/Verifications'));
    assert.equal(options.method, 'POST');
    assert.equal(options.redirect, 'manual');
    assert.equal(options.headers.Authorization, 'Basic ' + btoa(config.TWILIO_ACCOUNT_SID + ':' + config.TWILIO_AUTH_TOKEN));
    assert.equal(options.headers['Content-Type'], 'application/x-www-form-urlencoded');
    assert.deepEqual(Object.fromEntries(options.body), i
      ? {VerificationSid: sid, Code: '000123'}
      : {To: phone, Channel: 'sms'});
  }
});

test('invalid local requests never contact a provider', async t => {
  const f = mock(t, verification);
  await assert.rejects(sendSms({}, phone));
  await assert.rejects(sendSms({...config, SMS_COUNTRIES: 'JP'}, phone));
  for (const code of ['123', '12345a', '01234567890', 123456]) {
    assert.equal(await verifySms(config, phone, sid, code), false);
  }
  assert.equal(await verifySms(config, phone, 'malformed', '123456'), false);
  assert.equal(f.mock.callCount(), 0);
});

test('approvals require the exact challenge, service, account, channel and number', async t => {
  const f = mock(t, verification);
  const verify = () => verifySms(config, phone, sid, '000123');
  assert.equal(await verify(), false);
  for (const fields of [
    {status: 'expired', valid: true}, {sid: 'VE' + 'd'.repeat(32)}, {channel: 'email'},
    {to: '+14155550124'}, {account_sid: undefined}, {service_sid: 'VA' + 'e'.repeat(32)},
  ]) {
    f.mock.mockImplementation(async () => Response.json({...verification, status: 'approved', ...fields}));
    assert.equal(await verify(), false);
  }
  f.mock.mockImplementation(async () => Response.json({...verification, status: 'approved'}, {status: 404}));
  assert.equal(await verify(), false);
});

test('failed sends expose no phone numbers, provider secrets or upstream response bodies', async t => {
  const f = mock(t, {...verification, sid: null});
  const fail = () => assert.rejects(sendSms(config, phone), {message: 'SMS verification unavailable.'});
  await fail();
  f.mock.mockImplementation(async () => Response.json({message: phone}, {status: 429}));
  await fail();
  f.mock.mockImplementation(async () => { throw new Error(phone + config.TWILIO_AUTH_TOKEN); });
  await fail();
  assert.equal(f.mock.callCount(), 3);
});
