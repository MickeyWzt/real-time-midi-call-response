declare namespace Cloudflare {
  interface Env extends StudioBindings {}
}
type StudioBindings = import('./lib/oauth').OAuthConfig & import('./lib/sms').SmsConfig & {
  DB?: D1Database;
  BUCKET?: R2Bucket;
  MD_AUTH?: string;
  MD_ORIGIN?: string;
  MD_IDENTITY_KEY?: string;
  MD_ADMIN_SUBJECT?: string;
  SMS_DAILY_LIMIT?: string;
};
