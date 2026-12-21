import { compileSync } from '@mdx-js/mdx';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import { transform } from 'sucrase';
import { remarkMathToMathBlock } from './mdx-plugins.mjs';
import { transformCanvasSource } from './source-transform.mjs';
import { ASKPDF_CANVAS_KIT } from './kit.jsx';

export const KIT_NAMES = Object.keys(ASKPDF_CANVAS_KIT).filter((name) => name !== 'Math');

const KIT_DESTRUCTURE = `var { ${KIT_NAMES.join(', ')} } = kit;`;

const TSX_KIT_IMPORT_RES =
  /import\s+(?:type\s+)?(?:\{[^}]+\}|\w+)\s+from\s+['"](?:\.\/askpdf-canvas-kit\.tsx|\.\/askpdf-kit|askpdf\/canvas-kit|@askpdf\/kit)['"]\s*;?\s*\n?/g;

const REACT_IMPORT_LINE =
  /^import\s+(?:(type)\s+)?(?:React(?:\s*,\s*\{([^}]*)\})?|\{([^}]*)\}|\*\s+as\s+(\w+))\s+from\s+['"]react['"]\s*;?\s*$/gm;

function preprocessTsx(source) {
  const reactBindings = new Set();
  let text = String(source || '');
  text = text.replace(REACT_IMPORT_LINE, (line, typeKw, namedWithReact, namedOnly, namespace) => {
    if (typeKw === 'type') return '';
    if (namespace) {
      reactBindings.add(namespace);
      return '';
    }
    const named = (namedWithReact || namedOnly || '').trim();
    if (!named) return '';
    for (const part of named.split(',')) {
      const trimmed = part.trim();
      if (!trimmed) continue;
      const [orig] = trimmed.split(/\s+as\s+/);
      if (orig && orig !== 'type') reactBindings.add(orig.trim());
    }
    return '';
  });
  text = text.replace(TSX_KIT_IMPORT_RES, '');
  if (reactBindings.size) {
    text = `const { ${[...reactBindings].join(', ')} } = React;\n${text}`;
  }
  return text;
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
    remarkPlugins: [remarkGfm, remarkMath, remarkMathToMathBlock],
  });
  let body = String(compiled.value || compiled);
  body = body.replace(/^import\s+[^;]+from\s+['"]react\/jsx-runtime['"];?\s*/gm, '');
  body = body.replace(/^import\s+[^;]+from\s+['"]react['"];?\s*/gm, '');
  body = body.replace(
    /^\s*(?:const|var|let)\s*\{[^}]*\}\s*=\s*arguments\[0\];?\s*$/gm,
    '',
  );
  body = body.replace(/\b_jsx\b/g, 'jsx');
  body = body.replace(/\b_jsxs\b/g, 'jsxs');
  body = body.replace(/\b_Fragment\b/g, 'Fragment');
  body = body.replace(/\.\.\.props\.components/g, '...kit, ...(props.components || {})');
  body = body.replace(/return\s*\{[^}]*\bdefault:\s*MDXContent\b[^}]*\};?/g, '');
  body = body.replace(/export\s+default\s+function\s+MDXContent/, 'function MDXContent');
  if (!/function\s+MDXContent/.test(body)) {
    throw new Error('MDX compile did not produce MDXContent');
  }
  return `${body}\nreturn MDXContent;`;
}

export async function compileCanvasComponentBody(format, source) {
  const transformed = await transformCanvasSource(format, source);
  if (format === 'tsx') return compileTsxComponentBody(transformed);
  if (format === 'mdx') return compileMdxComponentBody(transformed);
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

export async function compileCanvasIframeBootScript(format, source) {
  const body = await compileCanvasComponentBody(format, source);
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