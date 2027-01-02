import test from 'node:test';
import assert from 'node:assert/strict';
import {shouldOffer, takeIntent, setupLanguage} from '../instrument/live-ui/model-setup.mjs';

test('prompt on first use or initial failure, then respect dismissal', () => {
  for (const phase of ['idle', 'error']) {
    assert.equal(shouldOffer({phase, available:false, seen:false}), true);
    assert.equal(shouldOffer({phase, available:false, seen:true}), false);
  }
});

test('skip the prompt when cached, ready or already setting up', () => {
  assert.equal(shouldOffer({phase:'idle', available:true, seen:false}), false);
  for (const phase of ['checking', 'downloading', 'loading', 'ready']) {
    assert.equal(shouldOffer({phase, available:false, seen:false}), false);
  }
});

const now = 100000;
function session(raw) {
  const data = new Map([['md-amt-next-v1', raw]]);
  return {getItem:key => data.get(key) ?? null, removeItem:key => data.delete(key)};
}

test('a recent homepage choice transfers to the studio exactly once', () => {
  for (const action of ['download', 'file']) {
    const storage = session(JSON.stringify({action, time:now - 59999}));
    assert.equal(takeIntent(storage, now), action);
    assert.equal(takeIntent(storage, now), null);
  }
});

test('invalid, expired, future or inaccessible choices never start downloads', () => {
  for (const raw of ['{', 'null', '{"action":"download"}',
    JSON.stringify({action:'unknown', time:now}),
    JSON.stringify({action:'download', time:now - 60000}),
    JSON.stringify({action:'download', time:now + 1})]) {
    const storage = session(raw);
    assert.equal(takeIntent(storage, now), null);
    assert.equal(storage.getItem('md-amt-next-v1'), null);
  }
  assert.equal(takeIntent({getItem(){throw new Error('Storage disabled')}}, now), null);
});

test('Chinese browser locales use Chinese, other languages default to English', () => {
  for (const locale of ['zh', 'zh-CN', 'zh-Hant-TW', 'ZH-SG']) assert.equal(setupLanguage(locale), 'zh');
  for (const locale of ['en-US', 'fr', 'ja-JP', '']) assert.equal(setupLanguage(locale), 'en');
});
