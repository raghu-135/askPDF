import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { compileCanvasComponent } from './compile.mjs';

export function renderCanvasMarkup(format, source) {
  const Component = compileCanvasComponent(format, source);
  return renderToStaticMarkup(React.createElement(Component));
}