/**
 * Auto-quote unquoted flowchart/graph node labels that contain punctuation
 * Mermaid 9.x rejects (e.g. ":" and em dashes inside `[...]`).
 */

const FLOWCHART_HEADER_RE = /^\s*(flowchart|graph)\s/im;

/** Label needs quoting when it contains flowchart-delimiter-like punctuation. */
export function mermaidLabelNeedsQuoting(label) {
  const text = String(label || '').trim();
  if (!text || text.startsWith('"')) return false;
  return /[:";,|]|[\u2013\u2014]/.test(text);
}

function escapeQuotedLabel(label) {
  return `"${String(label).replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`;
}

/**
 * @param {string} line
 * @param {string} open
 * @param {string} close
 */
function quoteLabelsInDelimiters(line, open, close) {
  const openEsc = open.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const closeEsc = close.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp(
    `(\\b[A-Za-z_][\\w-]*)${openEsc}([^${closeEsc}"\\n]+)${closeEsc}`,
    'g',
  );
  return line.replace(re, (full, id, label) => {
    const trimmed = String(label).trim();
    if (!mermaidLabelNeedsQuoting(trimmed)) return full;
    return `${id}${open}${escapeQuotedLabel(trimmed)}${close}`;
  });
}

/**
 * @param {string} line
 */
function sanitizeFlowchartLine(line) {
  const trimmed = line.trim();
  if (!trimmed || trimmed.startsWith('%%')) return line;
  if (/^subgraph\b/i.test(trimmed)) {
    return line.replace(
      /^(\s*subgraph\s+[^\[]*)\[([^\]"\n]+)\]/i,
      (full, prefix, title) => {
        if (!mermaidLabelNeedsQuoting(title)) return full;
        return `${prefix}[${escapeQuotedLabel(title.trim())}]`;
      },
    );
  }
  if (/^end\s*$/i.test(trimmed)) return line;

  let out = line;
  out = quoteLabelsInDelimiters(out, '[[', ']]');
  out = quoteLabelsInDelimiters(out, '[(', ')]');
  out = quoteLabelsInDelimiters(out, '([', '])');
  out = quoteLabelsInDelimiters(out, '((', '))');
  out = quoteLabelsInDelimiters(out, '{{', '}}');
  out = quoteLabelsInDelimiters(out, '[', ']');
  out = quoteLabelsInDelimiters(out, '(', ')');
  out = quoteLabelsInDelimiters(out, '{', '}');
  return out;
}

/** Sanitize a Mermaid chart definition before render. */
export function sanitizeMermaidChart(chart) {
  const text = String(chart || '');
  if (!FLOWCHART_HEADER_RE.test(text)) return text;
  return text
    .split('\n')
    .map((line) => sanitizeFlowchartLine(line))
    .join('\n');
}