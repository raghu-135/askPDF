/** Test-only: execute server-built iframe boot scripts with the same globals the iframe exposes. */
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import * as jsxRuntime from 'react/jsx-runtime';
import { ASKPDF_CANVAS_KIT } from './kit.jsx';

export function renderBootScriptToStaticMarkup(bootScript) {
  let mounted = null;
  const canvasApi = {
    renderComponent(Component) {
      mounted = Component;
    },
  };
  const window = {
    __ASKPDF_REACT__: React,
    __ASKPDF_JSX__: jsxRuntime,
    __ASKPDF_KIT__: ASKPDF_CANVAS_KIT,
    __ASKPDF_CANVAS__: canvasApi,
    parent: { postMessage() {} },
  };
  // Node harness only — browser runs the same script as a normal inline <script>.
  const runner = new Function('window', `with (window) { ${bootScript} }`);
  runner(window);
  if (typeof mounted !== 'function') {
    throw new Error('boot script did not call renderComponent');
  }
  return renderToStaticMarkup(React.createElement(mounted));
}