import {sqliteTable, text, integer, blob, index, uniqueIndex, primaryKey} from 'drizzle-orm/sqlite-core';

// The owner is either a site-scoped ID on Sites or a random ID in a separate global database.
export const accounts = sqliteTable('accounts',{
  owner:text('owner').primaryKey().notNull(),
  alias:text('alias').notNull(),
  created:integer('created').notNull(),
});
export const works = sqliteTable('works',{
  owner:text('owner').notNull().references(()=>accounts.owner,{onDelete:'cascade'}),
  id:text('id').notNull(),
  title:text('title').notNull(),
  created:integer('created').notNull(),
  duration:integer('duration').notNull(),
  bpm:integer('bpm').notNull(),
  variant:text('variant').notNull(),
  human:integer('human').notNull(),
  ai:integer('ai').notNull(),
  starred:integer('starred').notNull().default(0),
  take:text('take').notNull(),
  midi:blob('midi',{mode:'buffer'}).notNull(),
},t=>[primaryKey({columns:[t.owner,t.id]}),index('works_by_owner_date').on(t.owner,t.created)]);

// Independent deployment only. Provider subjects (including phone numbers)
// are keyed digests. A unique index prevents implicit cross-account merging.
export const identities=sqliteTable('identities',{
  provider:text('provider').notNull(), subject:text('subject').notNull(),
  owner:text('owner').notNull().references(()=>accounts.owner,{onDelete:'cascade'}),
  created:integer('created').notNull(),
},t=>[primaryKey({columns:[t.provider,t.subject]}),uniqueIndex('one_per_method').on(t.owner,t.provider)]);
// During initial signup, a session owns a proposed UUID until profile consent.
export const sessions=sqliteTable('sessions',{
  digest:text('digest').primaryKey().notNull(),
  owner:text('owner').notNull(), provider:text('provider').notNull(), subject:text('subject').notNull(),
  created:integer('created').notNull(), expires:integer('expires').notNull(),
},t=>[index('session_owner').on(t.owner),index('session_expiry').on(t.expires)]);
export const flows=sqliteTable('flows',{
  digest:text('digest').primaryKey().notNull(), provider:text('provider').notNull(),
  session:text('session').notNull(), state:text('state').notNull(),
  verifier:text('verifier').notNull(), nonce:text('nonce').notNull(),
  attempts:integer('attempts').notNull().default(0), expires:integer('expires').notNull(),
},t=>[index('flow_expiry').on(t.expires)]);
export const limits=sqliteTable('limits',{
  bucket:text('bucket').primaryKey().notNull(),
  count:integer('count').notNull(), expires:integer('expires').notNull(),
},t=>[index('limit_expiry').on(t.expires)]);
export const smsConsent=sqliteTable('sms_consent',{
  id:text('id').primaryKey().notNull(), subject:text('subject').notNull(),
  version:text('version').notNull(), created:integer('created').notNull(),
},t=>[index('consent_time').on(t.created)]);

// UTC day numbers. No account, session, location or work joins on the
// optional browser measurements. Traffic counters have no visitor column.
export const analyticsViews=sqliteTable('analytics_views',{
  day:integer('day').notNull(),country:text('country').notNull(),
  views:integer('views').notNull(),
},t=>[primaryKey({columns:[t.day,t.country]})]);
export const analyticsDaily=sqliteTable('analytics_daily',{
  day:integer('day').notNull(),visitor:text('visitor').notNull(),
  flags:integer('flags').notNull(),
},t=>[primaryKey({columns:[t.day,t.visitor]})]);

// The operator is configured separately. A pending request never gives
// read access. A revoked viewer must obtain a new code and a fresh approval.
export const dashboardAccess=sqliteTable('dashboard_access',{
  subject:text('subject').primaryKey().notNull(),
  code:text('code').notNull().unique(),
  requested:integer('requested').notNull(),
  approved:integer('approved'),
  label:text('label'),
});
