import {env} from 'cloudflare:workers';
import {AfterMount} from '../after-mount';
export const dynamic='force-dynamic';

const project='https://github.com/MickeyWzt/real-time-midi-call-response';
export default function Privacy(){
 const sites=env.MD_AUTH==='sites';
 return <div className="shell">
 <header><a className="brand" href="/">Music Dialogue</a><nav><a href="/studio">Studio</a><a href="/studio?open=library">My library</a></nav></header>
 <main className="policy">
 <h1>Privacy &amp; credits</h1>
 <p>Music Dialogue Piano · Version {sites?'1.0':'1.1'} · Noncommercial research preview</p>
 <h2>Playing locally</h2>
 <p>The instrument and its AI run in your browser. We keep the last stopped performance as a draft in this tab during sign-in. Signing out clears this tab’s draft. Your theme, keyboard size and downloaded model can remain in browser storage. Model downloads connect to Hugging Face. You can also open a model file on your device.</p>
  {env.MD_AUTH==='global' && <section id="analytics" aria-labelledby="analytics-title">
   <h2 id="analytics-title">Usage statistics</h2>
   <p>We count successful homepage and studio page requests by day and approximate country or region from Cloudflare. These counters contain no browser or account IDs. We keep them for 90 UTC days. The owner and approved viewers can see aggregate statistics, including counts of accounts, new registrations and saved works.</p>
   <p>If you choose Allow, we keep a random ID in this browser to measure visits, return visits, studio use, playing, model downloads and readiness, AI requests, responses and errors. This choice is optional. Our analytics table stores a keyed digest of the ID and daily activity flags for 35 UTC days, separately from countries, account IDs and works. No notes, audio or titles are sent for analytics. The owner dashboard shows totals only.</p>
   <p>Declining removes the browser ID and stops new optional reports. Earlier records expire automatically. We respect Global Privacy Control and Do Not Track. Requests may use a separate short-lived address digest to limit abuse. You can play and save with either choice.</p>
   <div id="analytics-options" hidden>
    <p role="status" id="analytics-status"></p>
    <button type="button" id="analytics-yes">Allow</button>
    <button type="button" id="analytics-no">Decline</button>
   </div>
   <AfterMount src="/analytics-options.js"/>
   <h2>Dashboard access requests</h2>
   <p>Requesting access through Google creates a random reference number linked to a separate keyed digest of your Google ID. The site owner sees the number and request time. Pending requests expire after 24 hours. Approved access and the label assigned by the owner are kept until revoked. The dashboard uses a separate four-hour session. Viewers cannot open private libraries or manage access.</p>
  </section>}
 <h2>Signing in</h2>
 {sites ? <p>ChatGPT handles sign-in and supplies a site-specific user ID and account details. We display your email to you. When you create a profile, we store your site ID, display name and creation time. We never ask for your ChatGPT password.</p> : <>
 <p>You can play without a profile. If you sign in, the method you choose identifies you. Google or WeChat receives an authorization request when you select it. We use a keyed digest of your provider ID or verified phone number to recognize you. We do not store provider passwords, access tokens or plain phone numbers in your library.</p>
 <p>We set essential cookies to complete sign-in and keep you signed in for up to seven days. Verification requests expire after ten minutes. Finish creating your profile within 15 minutes. We save your display name, account ID, sign-in methods and creation time. You can link another method from Account shortly after signing in. Each method can belong to just one profile. Your library on the original ChatGPT site stays separate.</p>
 <h2 id="sms">SMS terms and privacy</h2>
 <p>Each time you opt in and request a code, Music Dialogue uses Twilio Verify to send one transactional sign-in text to your number. Standard message and data rates may apply. Delivery depends on your region and carrier. Carriers are not liable for delayed or undelivered messages. No marketing texts. Stop by making no further requests. Where supported, reply STOP to opt out or HELP for help.</p>
 <p>Cloudflare Turnstile processes browser and network signals when you open phone sign-in. Twilio and your carrier process your number and verification request. We record a keyed digest of the number, the consent version and time for 90 days, including after profile deletion. We use short-lived counters for abuse prevention. Mobile opt-in details are not shared for marketing.</p>
 <p>For SMS help, contact the maintainers through <a href={project+'/issues'}>project support</a>. Never post a phone number, verification code or personal details there. See <a href="https://www.twilio.com/en-us/legal/privacy">Twilio privacy</a> and <a href="https://www.cloudflare.com/privacypolicy/">Cloudflare privacy</a>.</p>
 </>}
 <h2>Saving privately</h2>
 <p>Only Save privately sends a performance to our library. We store its title, time, MIDI file, note and pedal events, piano settings and favorites. No microphone recordings are collected. We do not use your takes to train models, run advertising or publish them. Other players cannot browse your library. Authorized site operators may need access for support and service maintenance.</p>
 <h2>Storage and controls</h2>
 <p>The site uses {sites?'OpenAI Sites and ':''}Cloudflare infrastructure. Service providers may process requests and retain logs outside your country. Each library holds up to 100 takes. A take may last up to 30 minutes with 20,000 notes and 4,000 pedal events. Keep a downloaded copy of important work.</p>
 <h2>Export or delete</h2>
 <p>Open My library and select a take to download its MIDI or delete it from the live database. We keep saved takes until you delete them or your Music Dialogue account. Account settings let you rename or delete your profile and its takes without deleting your identity provider account. Infrastructure backups may have a separate retention period. For support, use the <a href={project}>project page</a>. Keep personal details and private music out of public issues.</p>
 <h2>Credits</h2>
 <p>Music Dialogue by Wang Zitong and Hu Sitong. <a href="/model/Source-LICENSE.txt">Source license</a> · <a href="/model/Piano-NOTICE.txt">Model terms and training credits</a> · <a href="/piano/grand/credits.txt">Salamander Grand Piano by Alexander Holm</a> · <a href="/model/onnxruntime-LICENSE.txt">ONNX Runtime</a> · <a href="/model/onnxruntime-ThirdPartyNotices.txt">Notices</a>. MAESTRO-based adaptations are subject to CC BY-NC-SA 4.0.</p>
 </main></div>
}
