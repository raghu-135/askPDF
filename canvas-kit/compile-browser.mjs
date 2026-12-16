import { transform } from 'sucrase';
import { evaluateSync } from '@mdx-js/mdx';
import * as runtime from 'react/jsx-runtime';
import React, { Fragment } from 'react';
import { ASKPDF_CANVAS_KIT } from './kit.jsx';

export const KIT_NAMES = new Set(Object.keys(ASKPDF_CANVAS_KIT));

const TSX_IMPORT_RE = /import\s+[^;]+from\s+['"]([^'"]+)['"]\s*;?/gm;

function preprocessTsx(source) {
  const text = String(source || '');
  return text
    .replace(/import\s+React[^;]*from\s+['"]react['"]\s*;?\n?/g, '')
    .replace(/import\s+\{[^}]+\}\s+from\s+['"]@askpdf\/kit['"]\s*;?\n?/g, '')
    .replace(/import\s+\{[^}]+\}\s+from\s+['"]askpdf\/canvas-kit['"]\s*;?\n?/g, '');
}

export function compileTsxComponent(source) {
  const body = preprocessTsx(source);
  if (!/export\s+default/.test(body)) {
    throw new Error('missing default export component');
  }
  const prepared = body.replace(/export\s+default/, 'const __AskpdfDefaultExport =');
  let code = transform(prepared, {
    transforms: ['typescript', 'jsx'],
    jsxRuntime: 'classic',
    production: true,
  }).code;
  const kit = ASKPDF_CANVAS_KIT;
  const factory = new Function(
    'React',
    'kit',
    `"use strict";\nconst { ${[...KIT_NAMES].join(', ')} } = kit;\n${code}\nreturn __AskpdfDefaultExport;`,
  );
  const Component = factory(React, kit);
  if (typeof Component !== 'function') {
    throw new Error('default export is not a component');
  }
  return Component;
}

export function compileMdxComponent(source) {
  const scope = {
    React,
    Fragment,
    ...runtime,
    ...ASKPDF_CANVAS_KIT,
    useMDXComponents: () => ASKPDF_CANVAS_KIT,
  };
  const mod = evaluateSync(String(source || ''), scope);
  const Component = mod?.default;
  if (typeof Component !== 'function') {
    throw new Error('MDX must default-export a component');
  }
  return Component;
}

export function compileCanvasComponent(format, source) {
  if (format === 'tsx') return compileTsxComponent(source);
  if (format === 'mdx') return compileMdxComponent(source);
  throw new Error(`unsupported canvas format: ${format}`);
}