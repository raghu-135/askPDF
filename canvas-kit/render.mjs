import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { compileCanvasComponent } from './compile.mjs';

export async function renderCanvasMarkup(format, source) {
  const Component = await compileCanvasComponent(format, source);
  return renderToStaticMarkup(React.createElement(Component));
}