/** Node-only: instantiate compiled canvas for validation and SSR tests. */
import React, { Fragment } from 'react';
import * as runtime from 'react/jsx-runtime';
import { ASKPDF_CANVAS_KIT } from './kit.jsx';
import { compileCanvasComponentBody, KIT_NAMES } from './compile-core.mjs';

export { KIT_NAMES } from './compile-core.mjs';

export async function compileCanvasComponent(format, source) {
  const body = await compileCanvasComponentBody(format, source);
  const factory = new Function(
    'React',
    'Fragment',
    'jsx',
    'jsxs',
    'kit',
    `"use strict";\nconst { ${KIT_NAMES.join(', ')} } = kit;\n${body}`,
  );
  const Component = factory(React, Fragment, runtime.jsx, runtime.jsxs, ASKPDF_CANVAS_KIT);
  if (typeof Component !== 'function') {
    throw new Error('compiled canvas is not a component');
  }
  return Component;
}