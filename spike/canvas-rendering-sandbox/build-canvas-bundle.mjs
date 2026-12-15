import * as esbuild from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.join(__dirname, 'dist');
const publicDir = path.join(__dirname, 'public');
fs.mkdirSync(outDir, { recursive: true });

const entry = path.join(__dirname, 'canvas-entry.tsx');
const entrySource = `import React, { Component } from 'react';
import { createRoot } from 'react-dom/client';
import SampleResearchCanvas from './sample-canvas.tsx';

function emit(msg) {
  window.parent.postMessage(msg, '*');
}

class CanvasErrorBoundary extends Component {
  state = { error: null };
  static getDerivedStateFromError(error) {
    return { error };
  }
  componentDidCatch(error) {
    emit({ type: 'askpdf-canvas-error', message: error?.message || String(error) });
  }
  render() {
    if (this.state.error) {
      return React.createElement('div', { role: 'alert' }, 'Canvas failed: ' + this.state.error.message);
    }
    return this.props.children;
  }
}

const root = document.getElementById('root');
if (!root) throw new Error('missing #root');
createRoot(root).render(
  React.createElement(CanvasErrorBoundary, null, React.createElement(SampleResearchCanvas)),
);

document.addEventListener('click', (ev) => {
  const target = ev.target;
  if (!(target instanceof HTMLElement)) return;
  if (target.id === 'probe-fetch') {
    fetch('https://example.com/')
      .then(() => emit({ type: 'askpdf-spike-probe', probe: 'fetch', ok: true }))
      .catch((err) =>
        emit({ type: 'askpdf-spike-probe', probe: 'fetch', ok: false, message: String(err?.message || err) }),
      );
  }
  if (target.id === 'probe-top-nav') {
    try {
      window.top.location.href = 'https://example.com/';
      emit({ type: 'askpdf-spike-probe', probe: 'top-nav', ok: true });
    } catch (err) {
      emit({ type: 'askpdf-spike-probe', probe: 'top-nav', ok: false, message: String(err?.message || err) });
    }
  }
});

window.addEventListener('error', (ev) => {
  emit({ type: 'askpdf-canvas-error', message: ev.message || 'unknown error' });
});
window.addEventListener('unhandledrejection', (ev) => {
  const message = ev.reason instanceof Error ? ev.reason.message : String(ev.reason);
  emit({ type: 'askpdf-canvas-error', message });
});
`;

fs.writeFileSync(entry, entrySource);

await esbuild.build({
  entryPoints: [entry],
  bundle: true,
  format: 'iife',
  platform: 'browser',
  target: 'es2020',
  outfile: path.join(outDir, 'canvas-bundle.js'),
  jsx: 'automatic',
  loader: { '.tsx': 'tsx' },
  minify: false,
  define: { 'process.env.NODE_ENV': '"production"' },
});

await esbuild.build({
  entryPoints: [path.join(__dirname, 'shadow-host-entry.tsx')],
  bundle: true,
  format: 'iife',
  platform: 'browser',
  target: 'es2020',
  outfile: path.join(outDir, 'shadow-host-bundle.js'),
  jsx: 'automatic',
  loader: { '.tsx': 'tsx' },
  minify: false,
  define: { 'process.env.NODE_ENV': '"production"' },
});

const bundle = fs.readFileSync(path.join(outDir, 'canvas-bundle.js'), 'utf8');
const template = fs.readFileSync(path.join(__dirname, 'canvas-frame-template.html'), 'utf8');
const frameHtml = template.replace('__CANVAS_BUNDLE__', bundle);

fs.mkdirSync(path.join(publicDir, 'frame'), { recursive: true });
fs.writeFileSync(path.join(publicDir, 'frame', 'srcdoc-document.html'), frameHtml);
fs.writeFileSync(path.join(publicDir, 'canvas-document.html'), frameHtml);

// Symlink dist for static server
fs.cpSync(outDir, path.join(publicDir, 'dist'), { recursive: true, force: true });

console.log('Built canvas bundles and frame HTML');