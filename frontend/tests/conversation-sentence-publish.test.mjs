import assert from 'node:assert/strict';
import test from 'node:test';

import {
  conversationSentencesEqual,
  publishConversationSentences,
} from '../src/lib/conversation-sentence-publish.ts';

test('publishConversationSentences skips redundant updates', () => {
  const current = [{ id: 0, text: 'Hello', itemIndex: 0, itemId: 'a' }];
  let calls = 0;
  publishConversationSentences(current, current, () => { calls += 1; });
  assert.equal(calls, 0);
  publishConversationSentences([{ id: 0, text: 'Hello world', itemIndex: 0, itemId: 'a' }], current, () => { calls += 1; });
  assert.equal(calls, 1);
});

test('conversationSentencesEqual compares sentence identity fields', () => {
  assert.equal(conversationSentencesEqual([], []), true);
  assert.equal(
    conversationSentencesEqual(
      [{ id: 0, text: 'a', itemIndex: 0, itemId: 'x' }],
      [{ id: 0, text: 'a', itemIndex: 0, itemId: 'x' }],
    ),
    true,
  );
  assert.equal(
    conversationSentencesEqual(
      [{ id: 0, text: 'a', itemIndex: 0, itemId: 'x' }],
      [{ id: 0, text: 'b', itemIndex: 0, itemId: 'x' }],
    ),
    false,
  );
});