import { compileSync } from '@mdx-js/mdx';
import { transform } from 'sucrase';

export const KIT_NAMES = [
  'Cite',
  'Callout',
  'Table',
  'BarChart',
  'Tabs',
  'Tab',
  'Collapsible',
  'ComparisonView',
  'ComparisonColumn',
  'ResearchCanvas',
];

const KIT_DESTRUCTURE = `var { ${KIT_NAMES.join(', ')} } = kit;`;

function preprocessTsx(source) {
  return String(source || '')
    .replace(/import\s+React[^;]*from\s+['"]react['"]\s*;?\n?/g, '')
    .replace(/import\s+\{[^}]+\}\s+from\s+['"]@askpdf\/kit['"]\s*;?\n?/g, '')
    .replace(/import\s+\{[^}]+\}\s+from\s+['"]askpdf\/canvas-kit['"]\s*;?\n?/g, '');
}

export function compileTsxComponentBody(source) {
  const body = preprocessTsx(source);
  if (!/export\s+default/.test(body)) {
    throw new Error('missing default export component');
  }
  const prepared = body.replace(/export\s+default/, 'var __AskpdfDefaultExport =');
  const code = transform(prepared, {
    transforms: ['typescript', 'jsx'],
    jsxRuntime: 'classic',
    production: true,
  }).code;
  return `${code}\nreturn __AskpdfDefaultExport;`;
}

export function compileMdxComponentBody(source) {
  const compiled = compileSync(String(source || ''), {
    outputFormat: 'function-body',
    development: false,
  });
  let body = String(compiled.value || compiled);
  body = body.replace(/^import\s+[^;]+from\s+['"]react\/jsx-runtime['"];?\s*/gm, '');
  body = body.replace(/^import\s+[^;]+from\s+['"]react['"];?\s*/gm, '');
  body = body.replace(
    /const \{Fragment: _Fragment, jsx: _jsx, jsxs: _jsxs\} = arguments\[0\];\s*/g,
    '',
  );
  body = body.replace(/\b_jsx\b/g, 'jsx');
  body = body.replace(/\b_jsxs\b/g, 'jsxs');
  body = body.replace(/\b_Fragment\b/g, 'Fragment');
  body = body.replace(/\.\.\.props\.components/g, '...kit, ...(props.components || {})');
  body = body.replace(/return \{\s*default: MDXContent\s*\};/, '');
  body = body.replace(/export\s+default\s+function\s+MDXContent/, 'function MDXContent');
  if (!/function\s+MDXContent/.test(body)) {
    throw new Error('MDX compile did not produce MDXContent');
  }
  return `${body}\nreturn MDXContent;`;
}

export function compileCanvasComponentBody(format, source) {
  if (format === 'tsx') return compileTsxComponentBody(source);
  if (format === 'mdx') return compileMdxComponentBody(source);
  throw new Error(`unsupported canvas format: ${format}`);
}

/** Browser-safe boot script: plain inline JS, no eval/new Function. */
export function buildIframeBootScript(componentBody) {
  const inner = String(componentBody || '').trim();
  return (
    '(function(){\n' +
    'var React=window.__ASKPDF_REACT__;\n' +
    'var Fragment=React.Fragment;\n' +
    'var jsx=window.__ASKPDF_JSX__.jsx;\n' +
    'var jsxs=window.__ASKPDF_JSX__.jsxs;\n' +
    'var kit=window.__ASKPDF_KIT__;\n' +
    'var Component=(function(React,Fragment,jsx,jsxs,kit){\n' +
    `"use strict";\n${KIT_DESTRUCTURE}\n` +
    `${inner}\n` +
    '})(React,Fragment,jsx,jsxs,kit);\n' +
    'window.__ASKPDF_CANVAS__.renderComponent(Component);\n' +
    '})();'
  );
}

export function compileCanvasIframeBootScript(format, source) {
  const body = compileCanvasComponentBody(format, source);
  return buildIframeBootScript(body);
}

const FORBIDDEN_IN_BOOT = [/\beval\s*\(/, /\bnew\s+Function\b/, /@mdx-js\/mdx/, /\bsucrase\b/, /\bevaluateSync\b/];

export function assertBootScriptCspSafe(script) {
  const text = String(script || '');
  for (const re of FORBIDDEN_IN_BOOT) {
    if (re.test(text)) {
      throw new Error(`compiled boot script violates CSP: ${re}`);
    }
  }
}