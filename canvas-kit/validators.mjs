import { extractCitationIds } from './shared.mjs';
import { compileCanvasComponent } from './compile.mjs';
import { ASKPDF_CANVAS_KIT } from './kit.jsx';
import { transform } from 'sucrase';

const KIT_NAMES = new Set(Object.keys(ASKPDF_CANVAS_KIT));

const MIN_BODY_CHARS = 80;

const FORBIDDEN_PATTERNS = [
  [/\bfetch\s*\(/, 'fetch'],
  [/\bXMLHttpRequest\b/, 'XMLHttpRequest'],
  [/\bimport\s*\(/, 'dynamic import'],
  [/https?:\/\//i, 'http url'],
  [/dangerouslySetInnerHTML/, 'dangerouslySetInnerHTML'],
  [/<script[\s>]/i, 'script tag'],
];

const TSX_ALLOWED_IMPORTS = new Set([
  'react',
  './askpdf-canvas-kit.tsx',
  './askpdf-kit',
  'askpdf/canvas-kit',
  '@askpdf/kit',
]);

function structured(code, message) {
  return { code, message };
}

function hasForbidden(text) {
  for (const [re, label] of FORBIDDEN_PATTERNS) {
    if (re.test(text)) return structured('forbidden_pattern', `forbidden pattern: ${label}`);
  }
  return null;
}

function checkCites(text, allowedIds) {
  const cites = extractCitationIds(text);
  const allowed = new Set((allowedIds || []).map((id) => String(id).toLowerCase()));
  const invalid = cites.filter((id) => !allowed.has(String(id).toLowerCase()));
  return { cites, invalid };
}

function validateTsxSyntax(text) {
  const errors = [];
  const importRe = /import\s+[^;]+from\s+['"]([^'"]+)['"]/g;
  let m;
  while ((m = importRe.exec(text))) {
    const spec = m[1];
    if (!TSX_ALLOWED_IMPORTS.has(spec) && !spec.startsWith('@askpdf/kit')) {
      errors.push(structured('import_not_allowed', `import not allowlisted: ${spec}`));
    }
  }
  if (!/export\s+default/.test(text)) {
    errors.push(structured('missing_default_export', 'missing default export component'));
  }
  try {
    transform(text, { transforms: ['typescript', 'jsx'] });
  } catch (e) {
    errors.push(structured('parse_error', `parse error: ${e.message}`));
  }
  return errors;
}

function validateMdxSurface(text) {
  const errors = [];
  if (/^import\s/m.test(text)) {
    errors.push(structured('mdx_import_forbidden', 'MDX forbids import statements'));
  }
  const compRe = /<([A-Z][A-Za-z0-9]*)\b/g;
  let m;
  while ((m = compRe.exec(text))) {
    if (!KIT_NAMES.has(m[1])) {
      errors.push(structured('component_not_allowed', `component not allowed: ${m[1]}`));
    }
  }
  return errors;
}

export function validateCanvasSource(format, source, allowedCiteIds) {
  const errors = [];
  const warnings = [];
  const text = String(source || '').trim();

  const forbid = hasForbidden(text);
  if (forbid) errors.push(forbid);

  if (text.length < MIN_BODY_CHARS) {
    errors.push(structured('too_short', 'canvas too short or empty'));
  }

  const { cites, invalid } = checkCites(text, allowedCiteIds);
  if (invalid.length) {
    errors.push(structured('unknown_cite', `unknown cite ids: ${invalid.join(', ')}`));
  }
  if (!cites.length) warnings.push({ code: 'no_citations', message: 'no citations detected' });

  if (format === 'tsx') {
    errors.push(...validateTsxSyntax(text));
  } else if (format === 'mdx') {
    errors.push(...validateMdxSurface(text));
    if (!/#\s+/.test(text)) {
      warnings.push({ code: 'no_heading', message: 'no markdown heading' });
    }
  } else {
    errors.push(structured('unsupported_format', `unsupported canvas format: ${format}`));
  }

  if (errors.length === 0) {
    try {
      compileCanvasComponent(format, text);
    } catch (e) {
      errors.push(structured('compile_error', `compile error: ${e.message}`));
    }
  }

  const flatErrors = errors.map((e) => (typeof e === 'string' ? e : e.message));
  return {
    ok: flatErrors.length === 0,
    errors: flatErrors,
    structuredErrors: errors,
    warnings: warnings.map((w) => w.message || w),
    citeIds: cites,
  };
}