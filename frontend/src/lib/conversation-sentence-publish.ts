import type { ConversationSentence } from './chat-sentence-cache';

export function conversationSentencesEqual(
  left: readonly ConversationSentence[],
  right: readonly ConversationSentence[],
): boolean {
  if (left.length !== right.length) return false;
  for (let index = 0; index < left.length; index += 1) {
    const a = left[index];
    const b = right[index];
    if (a.id !== b.id || a.itemIndex !== b.itemIndex || a.itemId !== b.itemId || a.text !== b.text) {
      return false;
    }
  }
  return true;
}

export function publishConversationSentences(
  next: ConversationSentence[],
  current: readonly ConversationSentence[],
  publish: (sentences: ConversationSentence[]) => void,
): void {
  if (!conversationSentencesEqual(current, next)) {
    publish(next);
  }
}