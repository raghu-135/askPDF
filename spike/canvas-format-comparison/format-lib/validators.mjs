/** @typedef {{ ok: boolean, errors: string[], citeIds: string[], warnings: string[] }} ValidationResult */

import { extractCitationIds } from './shared.mjs';

const MIN_BODY_CHARS = 80;
import { transform } from 'sucrase';

const FORBIDDEN_PATTERNS = [
  /\bfetch\s*\(/,
  /\bXMLHttpRequest\b/,
  /\bimport\s*\(/,
  /https?:\/\//i,
  /dangerouslySetInnerHTML/,
  /<script[\s>]/i,
];

const TSX_ALLOWED_IMPORTS = new Set(['react', './askpdf-canvas-kit.tsx', './askpdf-kit']);

function hasForbidden(text) {
  for (const re of FORBIDDEN_PATTERNS) {
    if (re.test(text)) return re.source;
  }
  return null;
}

function checkCites(text, allowedIds) {
  const cites = extractCitationIds(text);
  const allowed = new Set(allowedIds);
  const invalid = cites.filter((id) => !allowed.has(id));
  return { cites, invalid };
}

/**
 * @param {string} source
 * @param {{ allowedCiteIds: string[] }} opts
 * @returns {ValidationResult}
 */
export function validateTsx(source, opts) {
  const errors = [];
  const warnings = [];
  const text = source.trim();
  const forbid = hasForbidden(text);
  if (forbid) errors.push(`forbidden pattern: ${forbid}`);

  const importRe = /import\s+[^;]+from\s+['"]([^'"]+)['"]/g;
  let m;
  while ((m = importRe.exec(text))) {
    const spec = m[1];
    if (!TSX_ALLOWED_IMPORTS.has(spec) && !spec.startsWith('@askpdf/kit')) {
      errors.push(`import not allowlisted: ${spec}`);
    }
  }
  if (!/export\s+default\s+function/.test(text) && !/export\s+default/.test(text)) {
    errors.push('missing default export component');
  }
  try {
    transform(text, { transforms: ['typescript', 'jsx'] });
  } catch (e) {
    errors.push(`parse error: ${e.message}`);
  }
  const { cites, invalid } = checkCites(text, opts.allowedCiteIds);
  if (invalid.length) errors.push(`unknown cite ids: ${invalid.join(', ')}`);
  if (!cites.length) warnings.push('no citations detected');
  if (text.length < MIN_BODY_CHARS) errors.push('canvas too short or empty');
  return { ok: errors.length === 0, errors, warnings, citeIds: cites };
}

const HTML_ALLOWED_TAGS =
  /^(html|head|body|main|section|article|header|footer|h1|h2|h3|h4|p|ul|ol|li|table|thead|tbody|tr|th|td|div|span|button|canvas|svg|g|rect|text|style|strong|em|meta|title|link|script)$/i;

/**
 * @param {string} html
 * @param {{ allowedCiteIds: string[] }} opts
 */
export function validateHtml(html, opts) {
  const errors = [];
  const warnings = [];
  let m;
  const text = html.trim();
  const forbid = hasForbidden(text);
  if (forbid && !/<script[\s>]/i.test(forbid)) {
    // fetch in inline handler still caught
    if (forbid !== '<script[\\s>]') errors.push(`forbidden pattern: ${forbid}`);
  }
  if (/<script[\s>]/i.test(text)) {
    const scripts = [...text.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/gi)];
    if (scripts.length > 1) errors.push('multiple script blocks');
    if (scripts.length === 1 && /https?:\/\//i.test(scripts[0][2])) {
      errors.push('external URL in script');
    }
  }
  const tagRe = /<\/?([a-zA-Z0-9-]+)/g;
  while ((m = tagRe.exec(text))) {
    if (!HTML_ALLOWED_TAGS.test(m[1])) errors.push(`tag not allowed: ${m[1]}`);
  }
  const { cites, invalid } = checkCites(text, opts.allowedCiteIds);
  if (invalid.length) errors.push(`unknown cite ids: ${invalid.join(', ')}`);
  if (text.length < MIN_BODY_CHARS) errors.push('canvas too short or empty');
  return { ok: errors.length === 0, errors, warnings, citeIds: cites };
}

const MDX_COMPONENTS = new Set(['Cite', 'Callout', 'Table', 'BarChart', 'ResearchCanvas']);

/**
 * @param {string} mdx
 * @param {{ allowedCiteIds: string[] }} opts
 */
export function validateMdx(mdx, opts) {
  const errors = [];
  const warnings = [];
  const text = mdx.trim();
  const forbid = hasForbidden(text);
  if (forbid) errors.push(`forbidden pattern: ${forbid}`);
  if (/^import\s/m.test(text)) errors.push('MDX spike forbids import statements');
  const compRe = /<([A-Z][A-Za-z0-9]*)\b/g;
  let m;
  while ((m = compRe.exec(text))) {
    if (!MDX_COMPONENTS.has(m[1])) errors.push(`component not allowed: ${m[1]}`);
  }
  const { cites, invalid } = checkCites(text, opts.allowedCiteIds);
  if (invalid.length) errors.push(`unknown cite ids: ${invalid.join(', ')}`);
  if (!/#\s+/.test(text)) warnings.push('no markdown heading');
  if (text.length < MIN_BODY_CHARS) errors.push('canvas too short or empty');
  return { ok: errors.length === 0, errors, warnings, citeIds: cites };
}

/**
 * @param {string} md
 * @param {{ allowedCiteIds: string[] }} opts
 */
export function validateMarkdownJson(md, opts) {
  const errors = [];
  const warnings = [];
  const text = md.trim();
  const forbid = hasForbidden(text);
  if (forbid && forbid !== 'https?:\\/\\/') {
    errors.push(`forbidden pattern: ${forbid}`);
  }
  const blocks = [...text.matchAll(/```askpdf\s*([\s\S]*?)```/g)];
  if (!blocks.length) errors.push('missing ```askpdf fenced blocks');
  for (const b of blocks) {
    try {
      const obj = JSON.parse(b[1].trim());
      if (!obj.type) errors.push('askpdf block missing type');
      const allowed = new Set(['callout', 'table', 'bar_chart', 'cite_button']);
      if (obj.type && !allowed.has(obj.type)) errors.push(`block type not allowed: ${obj.type}`);
      if (obj.citeId && !opts.allowedCiteIds.includes(obj.citeId)) {
        errors.push(`block citeId not allowed: ${obj.citeId}`);
      }
    } catch (e) {
      errors.push(`invalid askpdf JSON: ${e.message}`);
    }
  }
  const { cites, invalid } = checkCites(text, opts.allowedCiteIds);
  if (invalid.length) errors.push(`unknown cite ids: ${invalid.join(', ')}`);
  if (!/\[src_/.test(text) && !cites.length) warnings.push('no bracket cite markers in prose');
  if (text.length < MIN_BODY_CHARS) errors.push('canvas too short or empty');
  return { ok: errors.length === 0, errors, warnings, citeIds: cites };
}

export const FORMATS = {
  tsx: { id: 'tsx', label: 'A: React TSX + kit', validate: validateTsx },
  html: { id: 'html', label: 'B: Single-file HTML', validate: validateHtml },
  mdx: { id: 'mdx', label: 'C: MDX + components', validate: validateMdx },
  md_json: { id: 'md_json', label: 'D: Markdown + JSON blocks', validate: validateMarkdownJson },
};