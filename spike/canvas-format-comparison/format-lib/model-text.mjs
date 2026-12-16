/**
 * Normalize model assistant text (fences, OpenRouter reasoning-heavy responses).
 */

export function stripFences(text) {
  if (!text || typeof text !== 'string') return '';
  let trimmed = text.trim();
  const fenceRe = /```(?:[\w-]+)?\s*\n?([\s\S]*?)```/g;
  const blocks = [...trimmed.matchAll(fenceRe)].map((m) => m[1].trim()).filter(Boolean);
  if (blocks.length === 1) return blocks[0];
  if (blocks.length > 1) {
    return blocks.reduce((a, b) => (b.length > a.length ? b : a), '');
  }
  const single = trimmed.match(/^```(?:\w+)?\s*\n?([\s\S]*?)```$/);
  if (single) return single[1].trim();
  return trimmed;
}

function collectStrings(...values) {
  const out = [];
  for (const v of values) {
    if (typeof v === 'string' && v.trim()) out.push(v.trim());
  }
  return out;
}

/** Prefer visible content; fall back to reasoning only if it looks like canvas source. */
export function extractAssistantText(choice) {
  const msg = choice?.message ?? choice ?? {};
  let content = msg.content;
  if (Array.isArray(content)) {
    content = content
      .map((p) => (typeof p === 'string' ? p : p?.text || p?.content || ''))
      .join('\n');
  }
  content = typeof content === 'string' ? content.trim() : '';

  const reasoning =
    typeof msg.reasoning === 'string'
      ? msg.reasoning.trim()
      : typeof msg.reasoning_content === 'string'
        ? msg.reasoning_content.trim()
        : '';

  if (content) return stripFences(content);

  if (reasoning && looksLikeCanvas(reasoning)) return stripFences(reasoning);
  return '';
}

/** Drop chat preambles; keep the canvas-shaped tail of the response. */
export function extractCanvasBody(text, formatId) {
  const stripped = stripFences(text || '');
  if (!stripped) return '';

  if (formatId === 'tsx') {
    const markers = [
      stripped.search(/import\s+[\s\S]*?from\s+['"]react['"]/),
      stripped.search(/export\s+default\s+function/),
      stripped.search(/export\s+default\s+\(/),
    ].filter((i) => i >= 0);
    if (markers.length) return stripped.slice(Math.min(...markers)).trim();
  }

  if (formatId === 'html') {
    const doc = stripped.match(/<!DOCTYPE[\s\S]*?<\/html>/i) || stripped.match(/<html[\s\S]*?<\/html>/i);
    if (doc) return doc[0].trim();
    if (stripped.includes('<main')) {
      const main = stripped.match(/<main[\s\S]*?<\/main>/i);
      if (main) return main[0].trim();
    }
  }

  if (formatId === 'mdx' || formatId === 'md_json') {
    const hash = stripped.search(/^#\s+/m);
    if (hash > 0) return stripped.slice(hash).trim();
    const fence = stripped.search(/```askpdf/m);
    if (fence > 0) return stripped.slice(fence).trim();
  }

  if (/^(the user wants|here'?s|sure[,!]|certainly|i will|i'll)\b/i.test(stripped.slice(0, 100))) {
    if (!looksLikeCanvas(stripped)) return '';
  }

  return stripped;
}

function looksLikeCanvas(text) {
  const t = text.trim();
  if (t.length < 40) return false;
  return (
    /export\s+default/.test(t) ||
    /<html[\s>]/i.test(t) ||
    /<main\b/i.test(t) ||
    /^#\s+/m.test(t) ||
    /```askpdf/i.test(t) ||
    /<Cite\s+/i.test(t) ||
    /data-cite-id=/i.test(t)
  );
}

/** Optional OpenRouter body flags (reasoning toggles are model-specific; avoid 400s). */
export function chatCompletionExtraBody(_model) {
  return {};
}