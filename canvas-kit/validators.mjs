import { extractCitationIds } from './shared.mjs';
import { transform } from 'sucrase';

const MIN_BODY_CHARS = 80;

const FORBIDDEN_PATTERNS = [
  /\bfetch\s*\(/,
  /\bXMLHttpRequest\b/,
  /\bimport\s*\(/,
  /https?:\/\//i,
  /dangerouslySetInnerHTML/,
  /<script[\s>]/i,
];

const TSX_ALLOWED_IMPORTS = new Set(['react', './askpdf-canvas-kit.tsx', './askpdf-kit']);

const MDX_COMPONENTS = new Set(['Cite', 'Callout', 'Table', 'BarChart', 'ResearchCanvas']);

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

export function validateMdx(mdx, opts) {
  const errors = [];
  const warnings = [];
  const text = mdx.trim();
  const forbid = hasForbidden(text);
  if (forbid) errors.push(`forbidden pattern: ${forbid}`);
  if (/^import\s/m.test(text)) errors.push('MDX forbids import statements');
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

export function validateCanvasSource(format, source, allowedCiteIds) {
  const opts = { allowedCiteIds: allowedCiteIds || [] };
  if (format === 'tsx') return validateTsx(source, opts);
  if (format === 'mdx') return validateMdx(source, opts);
  return { ok: false, errors: [`unknown format: ${format}`], warnings: [], citeIds: [] };
}