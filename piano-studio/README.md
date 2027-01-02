# Music Dialogue Piano Studio

[Open Piano Studio 1.1](https://music-dialogue-studio.hstonell709.workers.dev/studio) · [My library](https://music-dialogue-studio.hstonell709.workers.dev/studio?open=library) · [Privacy and credits](https://music-dialogue-studio.hstonell709.workers.dev/privacy)

The live 1.1 studio uses Google sign-in. The [original 1.0 library](https://music-dialogue-piano.hstonell709.chatgpt.site/studio?open=library) uses ChatGPT sign-in. The independent Worker supports Google OpenID Connect, WeChat website QR login and international phone verification through Twilio Verify. Each method stays hidden until configured. A source release does not activate provider services.

The original site and independent deployment have separate databases. Use the original site to access existing takes. Identity linking works within the independent studio only. Sign in with an existing method, open **Account** and choose **Link** within 15 minutes. Verify the new method to use the same library. Signing up separately with another identity creates a separate library. Accounts are never merged by email or name.

## Local checks

Clone the repository and run these commands in `piano-studio/` with Node 22.13+ or Node 24 and npm.

```sh
npm ci
npm run build
npm test
node_modules/.bin/tsc --noEmit
npm run test:global
npm run test:admin
```

The global integration test runs a local Worker, temporary D1 database and synthetic providers. It checks sign-in, cancellation, one-time state, account creation, explicit linking, ownership, SMS consent, throttling, deletion and sign-out. It sends no messages. Use `npm start -- --port 8796` for a guest-only preview.

To check the original hosted identity adapter on loopback, initialize a fresh local database once and start a local Worker.

```sh
npm run cf -- d1 execute DB --local --config dist/server/wrangler.json --persist-to .wrangler/state --file drizzle/0000_naive_doorman.sql
npm run start:sites
```

Run `node tests/check-api.mjs` in another terminal. This test uses synthetic Sites identity headers. **Never expose the development server or the Sites test adapter directly to the Internet.** Only the Sites dispatch service strips untrusted headers and provides authenticated ones. Use `MD_AUTH=sites` exclusively behind that service or on loopback. Site IDs, service credentials and production data are excluded.

## Independent deployment

Use a separate Cloudflare Worker and D1 database. The following commands create cloud resources when run against a signed-in Cloudflare account. Confirm your account and plan before deploying. Skip database creation on upgrades. Set the exact HTTPS origin from the Worker name and the account’s [workers.dev subdomain](https://developers.cloudflare.com/workers/configuration/routing/workers-dev/) or a configured custom domain.

```sh
npm run cf -- login --scopes account:read user:read workers_scripts:write d1:write
npm run cf -- d1 create music-dialogue-global
export MD_DB_ID='<D1 UUID>'
export MD_ORIGIN='https://music-dialogue-studio.<account-subdomain>.workers.dev'
npm run build
npm run global:config
npm run cf -- deploy --dry-run --config dist/server/global.json
npm run cf -- d1 migrations apply DB --remote --config dist/server/global.json
npm run cf -- deploy --config dist/server/global.json --secrets-file .env.production
```

Regenerate the config after each build. It contains public settings only. A deploy without the secrets file preserves previously uploaded secrets. Keep the local secrets file out of Git and limit file access to the operator. Store secrets in an approved secret manager. Never paste them into support requests or publish them with the application.

| Server secret | Configuration |
| --- | --- |
| MD_IDENTITY_KEY | Generate once with a secure random generator, 32 bytes encoded as 64 hex characters. Keep a secure backup. Replacing it changes every identity digest and prevents sign-in to existing libraries. |
| MD_ADMIN_SUBJECT | Independent deployment only. Set this secret to the existing keyed digest of the verified owner's Google subject. Access stays closed without it. Do not use a display name, email, account UUID or the first sign-up as an authorization rule. |
| GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET | [Google web client](https://developers.google.com/identity/openid-connect/openid-connect) with the exact redirect URI `$MD_ORIGIN/api/auth/callback/google`. Request only `openid`. Configure the intended audience and publish the OAuth application before inviting users. |
| WECHAT_APP_ID, WECHAT_APP_SECRET | Approved website application at [WeChat Open Platform](https://open.weixin.qq.com/). Authorize the site domain for `$MD_ORIGIN/api/auth/callback/wechat`. This integration uses website QR login and an app-scoped OpenID. |
| TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_VERIFY_SERVICE_SID | [Twilio Verify](https://www.twilio.com/docs/verify/api/verification) with SMS enabled. Use a dedicated account or subaccount. Review [supported destinations and template requirements](https://www.twilio.com/docs/verify/verify-countries-and-regions-deliverability) and configure geographic permissions and spending alerts first. SMS incurs provider charges. |
| TURNSTILE_SITE_KEY, TURNSTILE_SECRET_KEY | [Turnstile](https://developers.cloudflare.com/turnstile/get-started/server-side-validation/) for the exact hostname. Only the site key goes to the browser. SMS requires both sets of credentials. |

Set `SMS_COUNTRIES` to a comma-separated list of enabled two-letter country codes before generating the config to limit service to those markets. An empty list allows all supported numbers subject to provider restrictions. Set `SMS_DAILY_LIMIT` before generating the config to cap attempts across the application. The default is 50 per 24-hour window. This limits sends and cannot guarantee a monetary ceiling. SMS opt-in is required for each request. Review [provider consent requirements](https://www.twilio.com/docs/verify/consent-opt-in) and the privacy page before turning SMS on.

Check `/api/session` for the configured provider names, then run a real redirect and private save/reopen for each enabled method. Confirm sign-out and regional delivery before announcing availability. The Worker schedules hourly expiry cleanup. Keep OAuth codes, phone numbers, cookies and provider responses out of logs. Independent requests use opaque, revocable cookies. The database stores keyed provider identifiers, display names and saved works. Profile deletion removes linked identities, sessions and works. Pseudonymous SMS consent records expire after 90 days.

## Operations dashboard

Open `/admin` and sign in using the authorized Google account. A separate Google OpenID flow reuses the registered callback and verifies the allowlist on the server. The administrative session lasts four hours and never grants access to a studio library. The public login shell contains no analytics data. The overview API checks the live session on every read. To rotate access, replace the owner secret and revoke earlier admin sessions.

For a new operator, verify the intended Google subject independently. Derive the lowercase hex HMAC-SHA256 of `JSON.stringify(['google','accounts.google.com',subject])` using the exact `MD_IDENTITY_KEY` string as the key, matching `lib/auth.ts`. Keep all values outside the repository. Apply migrations through 0003 before deploying. The hourly maintenance task trims the analytics tables and clears expired requests.

### Read-only collaborators

Share the [request page](https://music-dialogue-studio.hstonell709.workers.dev/admin?join=1) with the intended collaborator. Signing in with Google there creates a pending request valid for 24 hours. Ask the collaborator to send the full request number through a familiar private channel. The link and number alone confer no access.

The owner opens [访问管理](https://music-dialogue-studio.hstonell709.workers.dev/admin?manage=1), matches the request number, enters a private label and chooses 批准. The applicant can keep the request page open or return to `/admin` with the same Google account. Approved viewers can read aggregate reports only. The management controls and CSV export button are reserved for the owner. Viewers can still copy statistics they see.

Use 拒绝 to discard a pending request or 撤销 to revoke an active grant across sessions. Each grant is bound to a separate keyed Google subject and a request number. Revoking and approving a subsequent application does not restore old sessions. Labels and numbers never authenticate a user.

The Chinese dashboard provides 1, 7 and 30 UTC day views, a daily CSV, request regions, current account and work totals, and registrations by creation date for remaining accounts. Successful home and studio page requests increment daily region counters kept for 90 UTC days. They include reloads and may include bots. The page counters have no browser IDs.

After an explicit opt-in, the browser reports a random identifier and fixed activity labels without cookies. A distinct keyed digest and daily flags are kept for 35 UTC days. These rows contain no country, account, title, notes, MIDI or audio. Change the setting at `/privacy#analytics`. Declining clears the local ID. Global Privacy Control and Do Not Track disable optional reports. Optional events are client-reported and can be incomplete. Do not use them for billing.

Downloads and replies count browsers reaching both stages at least once in the selected window, divided by browsers starting the respective action. The AI reply requires a live user call and a successful unmuted audio attack. Local files and cache hits can make the model ready without a download. Day-one retention uses the first recorded visit within the retained 35 days, restricted to the selected period and cohorts with a complete next UTC day.

## Instrument and data

The first visit to the homepage or studio prompts the player to download AMT Small (512 MB), open an existing model, or use the piano alone. A complete browser cache skips the prompt. The download starts only on request, supports pause and resume, and stays on the player's device. After dismissing the prompt, use **Enable AI** in the studio to reopen it. The prompt and language choice are saved in this browser, independently of sign-in.

The build uses the browser modules from `../integrations/motif-dialogue-web/browser/src` and the original assets from `../docs/live-ui`. Edit `instrument/live-ui`. The build runs `scripts/instrument.mjs` to assemble the player, matching ONNX worker, piano samples and notices. The studio records MIDI events, pedal changes and settings. It never records the microphone. Each library holds 100 takes, with up to 30 minutes, 20,000 notes and 4,000 pedal changes per take.

Keep existing database migrations immutable. After edits to `db/schema.ts`, run `npm run db:generate`, inspect the new migration, test on a fresh database and apply only pending changes.

Original instrument copyright Wang Zitong and Hu Sitong. Integrated from MickeyWzt/real-time-midi-call-response at baeff929c15d66377e7fa2cde0dc56f9bc3cd7ff. See the [source license](../LICENSE), [model terms](../docs/live-ui/model/) and [piano credits](../docs/live-ui/piano/grand/credits.txt). This is a noncommercial research preview.
