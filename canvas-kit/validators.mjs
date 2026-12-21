import { extractCitationIds } from './shared.mjs';
import { transform } from 'sucrase';
import { compileCanvasComponent } from './compile.mjs';
import { ASKPDF_CANVAS_KIT } from './kit.jsx';
import { findSecurityViolation } from './security-patterns.mjs';

const KIT_NAMES = new Set(Object.keys(ASKPDF_CANVAS_KIT));

const FLAT_KIT_COMPONENTS = [...KIT_NAMES].sort().join(', ');

const MIN_BODY_CHARS = 80;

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
    if (/^import\s+type\s+/m.test(m[0])) {
      continue;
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

function validateJsxMemberComponents(text, errors) {
  const memberRe = /<([A-Z][A-Za-z0-9]*)\.([A-Z][A-Za-z0-9]*)\b/g;
  let match;
  while ((match = memberRe.exec(text))) {
    const parent = match[1];
    const child = match[2];
    errors.push(
      structured(
        'kit_flat_api_required',
        `Invalid JSX tag <${parent}.${child}>. Use flat kit components only (e.g. <Tab> inside <Tabs>, <Table columns={...} rows={...} />). Allowed: ${FLAT_KIT_COMPONENTS}`,
      ),
    );
  }
}

function validateUppercaseComponents(text, errors) {
  const compRe = /<([A-Z][A-Za-z0-9]*)\b/g;
  let m;
  while ((m = compRe.exec(text))) {
    const name = m[1];
    if (KIT_NAMES.has(name)) continue;
    errors.push(
      structured(
        'component_not_allowed',
        `Unknown component <${name}>. Use only askpdf canvas-kit components: ${FLAT_KIT_COMPONENTS}`,
      ),
    );
  }
}

function validatePdfFigureProps(text, errors) {
  const figureRe = /<PdfFigure\b([^>]*)\/?>/g;
  let match;
  while ((match = figureRe.exec(text))) {
    const attrs = match[1] || '';
    const hasDocumentId = /\b(?:documentId|doc)\s*=/.test(attrs);
    const hasAssetId = /\b(?:assetId|id)\s*=/.test(attrs);
    const hasPage = /\bpage\s*=/.test(attrs);
    if (!hasDocumentId) {
      errors.push(structured('pdf_figure_document_required', 'PdfFigure requires documentId'));
    }
    if (!hasAssetId && !hasPage) {
      errors.push(structured('pdf_figure_target_required', 'PdfFigure requires assetId or page'));
    }
  }
}

function validateMdxSurface(text) {
  const errors = [];
  if (/^import\s/m.test(text)) {
    errors.push(structured('mdx_import_forbidden', 'MDX forbids import statements'));
  }
  validateJsxMemberComponents(text, errors);
  validateUppercaseComponents(text, errors);
  validatePdfFigureProps(text, errors);
  return errors;
}

export async function validateCanvasSource(format, source, allowedCiteIds) {
  const errors = [];
  const warnings = [];
  const text = String(source || '').trim();

  const forbid = findSecurityViolation(text);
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
    validateJsxMemberComponents(text, errors);
    validateUppercaseComponents(text, errors);
    validatePdfFigureProps(text, errors);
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
      await compileCanvasComponent(format, text);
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