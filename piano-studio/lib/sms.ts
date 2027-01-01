import parsePhoneNumber, { isSupportedCountry } from 'libphonenumber-js/max';

export type SmsConfig = {
  TWILIO_ACCOUNT_SID?: string;
  TWILIO_AUTH_TOKEN?: string;
  TWILIO_VERIFY_SERVICE_SID?: string;
  TURNSTILE_SITE_KEY?: string;
  TURNSTILE_SECRET_KEY?: string;
  SMS_COUNTRIES?: string;
};

const verificationSid = /^VE[0-9a-fA-F]{32}$/;
const dummyWidgetKey = /^[123]x0{18,}[A-Z]{2}$/;
const unavailable = () => new Error('SMS verification unavailable.');

function countries(config: SmsConfig) {
  const raw = config.SMS_COUNTRIES?.trim();
  if (!raw) return undefined;
  return raw.split(',').map(value => value.trim().toUpperCase());
}

export function smsEnabled(config: SmsConfig): boolean {
  const keys = [config.TURNSTILE_SITE_KEY, config.TURNSTILE_SECRET_KEY];
  return /^AC[0-9a-fA-F]{32}$/.test(config.TWILIO_ACCOUNT_SID ?? '')
    && /^VA[0-9a-fA-F]{32}$/.test(config.TWILIO_VERIFY_SERVICE_SID ?? '')
    && !!config.TWILIO_AUTH_TOKEN?.trim()
    && keys.every(key => !!key?.trim() && !dummyWidgetKey.test(key.trim()))
    && (countries(config)?.every(code => isSupportedCountry(code)) ?? true);
}

export function normalizePhone(config: SmsConfig, raw: string): string {
  const invalid = () => new Error('Enter a supported mobile number with country code.');
  if (typeof raw !== 'string' || raw.length > 48 || !/^\+[1-9][0-9 ().-]+$/.test(raw.trim())) {
    throw invalid();
  }
  const phone = parsePhoneNumber(raw.trim(), {extract: false});
  const allowed = countries(config);
  if (!phone?.country || !phone.isValid() || !/^\+[1-9]\d{1,14}$/.test(phone.number)
    || (allowed && (!allowed.every(code => isSupportedCountry(code)) || !allowed.includes(phone.country)))) {
    throw invalid();
  }
  // Numbering plans such as +1 do not distinguish landlines from mobile lines.
  const type = phone.getType();
  if (type !== 'MOBILE' && type !== 'FIXED_LINE_OR_MOBILE') throw invalid();
  return phone.number;
}

// Supply the configured public hostname and the trusted edge IP, never form fields.
export async function checkHuman(config: SmsConfig, token: string, ip: string, hostname: string): Promise<boolean> {
  if (!smsEnabled(config) || !hostname || !ip || typeof token !== 'string'
    || !token.trim() || token.length > 2048) return false;
  try {
    const response = await fetch('https://challenges.cloudflare.com/turnstile/v0/siteverify', {
      method: 'POST',
      redirect: 'manual',
      signal: AbortSignal.timeout(5000),
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({secret: config.TURNSTILE_SECRET_KEY, response: token, remoteip: ip}),
    });
    if (!response.ok) return false;
    const result = await response.json() as Record<string, unknown>;
    return result.success === true && result.action === 'sms' && result.hostname === hostname;
  } catch {
    return false;
  }
}

// Never retry a send automatically. Keep provider responses (including PII) out
// of application errors and restrict all requests to the Verify service.
async function twilio(config: SmsConfig, phone: string, path: 'Verifications' | 'VerificationCheck',
  fields: Record<string, string>): Promise<Record<string, unknown>> {
  if (!smsEnabled(config) || normalizePhone(config, phone) !== phone) throw unavailable();
  const service = config.TWILIO_VERIFY_SERVICE_SID;
  const account = config.TWILIO_ACCOUNT_SID;
  const response = await fetch(`https://verify.twilio.com/v2/Services/${service}/${path}`, {
    method: 'POST',
    redirect: 'manual',
    signal: AbortSignal.timeout(9000),
    headers: {
      Authorization: 'Basic ' + btoa(account + ':' + config.TWILIO_AUTH_TOKEN),
      'Content-Type': 'application/x-www-form-urlencoded',
    },
    body: new URLSearchParams(fields),
  });
  if (!response.ok) throw unavailable();
  const result = await response.json() as Record<string, unknown>;
  if (result.service_sid !== service || result.account_sid !== account
    || result.to !== phone || result.channel !== 'sms') throw unavailable();
  return result;
}

export async function sendSms(config: SmsConfig, phone: string): Promise<string> {
  try {
    const result = await twilio(config, phone, 'Verifications', {To: phone, Channel: 'sms'});
    if (result.status === 'pending' && typeof result.sid === 'string' && verificationSid.test(result.sid)) {
      return result.sid;
    }
  } catch {
    // Do not propagate response bodies, network errors or phone numbers.
  }
  throw unavailable();
}

export async function verifySms(config: SmsConfig, phone: string, sid: string, code: string): Promise<boolean> {
  if (typeof sid !== 'string' || !verificationSid.test(sid)
    || typeof code !== 'string' || !/^\d{4,10}$/.test(code)) return false;
  try {
    const result = await twilio(config, phone, 'VerificationCheck', {VerificationSid: sid, Code: code});
    return result.sid === sid && result.status === 'approved';
  } catch {
    return false;
  }
}
