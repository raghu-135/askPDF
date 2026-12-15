import fs from 'node:fs';
import path from 'node:path';
import * as esbuild from 'esbuild';
import { SANDBOX_ROOT, SPIKE_ROOT } from './shared.mjs';

const FRAME_TEMPLATE = fs.readFileSync(
  path.join(SANDBOX_ROOT, 'canvas-frame-template.html'),
  'utf8',
);
const HTML_KIT = fs.readFileSync(path.join(SPIKE_ROOT, 'format-lib/html-kit-snippet.js'), 'utf8');

const BASE_CSS = `
  body { font-family: system-ui, sans-serif; margin: 12px; color: #1a1a1a; line-height: 1.45; }
  .card, section { border: 1px solid #d4d4d8; border-radius: 8px; padding: 12px 16px; margin-bottom: 12px; }
  .cite, [data-cite-id] { background: #e8f0fe; border: none; color: #1a56db; cursor: pointer; text-decoration: underline; font: inherit; padding: 0 2px; }
  .callout { border-left: 4px solid #f59e0b; background: #fffbeb; padding: 8px 12px; margin: 8px 0; }
  table { border-collapse: collapse; width: 100%; font-size: 14px; }
  th, td { border: 1px solid #d4d4d8; padding: 6px 8px; text-align: left; }
  th { background: #f4f4f5; }
`;

async function bundleTsx(userSource, workDir) {
  fs.mkdirSync(workDir, { recursive: true });
  const kitSrc = fs.readFileSync(path.join(SANDBOX_ROOT, 'askpdf-canvas-kit.tsx'), 'utf8');
  fs.writeFileSync(path.join(workDir, 'askpdf-canvas-kit.tsx'), kitSrc);
  fs.writeFileSync(path.join(workDir, 'user-canvas.tsx'), userSource);
  const entry = `
import React, { Component } from 'react';
import { createRoot } from 'react-dom/client';
import UserCanvas from './user-canvas.tsx';

function emit(msg) { window.parent.postMessage(msg, '*'); }

class CanvasErrorBoundary extends Component {
  state = { error: null };
  static getDerivedStateFromError(error) { return { error }; }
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
createRoot(root).render(
  React.createElement(CanvasErrorBoundary, null, React.createElement(UserCanvas)),
);
`;
  fs.writeFileSync(path.join(workDir, 'entry.tsx'), entry);
  const out = path.join(workDir, 'canvas-bundle.js');
  await esbuild.build({
    entryPoints: [path.join(workDir, 'entry.tsx')],
    bundle: true,
    format: 'iife',
    platform: 'browser',
    target: 'es2020',
    outfile: out,
    jsx: 'automatic',
    loader: { '.tsx': 'tsx' },
    minify: false,
    define: { 'process.env.NODE_ENV': '"production"' },
    logLevel: 'silent',
  });
  return fs.readFileSync(out, 'utf8');
}

function wrapBundle(bundleJs) {
  return FRAME_TEMPLATE.replace('__CANVAS_BUNDLE__', bundleJs).replace(
    /<style>[\s\S]*?<\/style>/,
    `<style>${BASE_CSS}</style>`,
  );
}

function mdxToHtml(mdx) {
  let html = mdx;
  html = html.replace(/^### (.*)$/gm, '<h3>$1</h3>');
  html = html.replace(/^## (.*)$/gm, '<h2>$1</h2>');
  html = html.replace(/^# (.*)$/gm, '<h1>$1</h1>');
  html = html.replace(/<Cite\s+id="([^"]+)"[^>]*>([\s\S]*?)<\/Cite>/gi, (_, id, label) => {
    const text = label.trim() || id;
    return `<button type="button" class="cite" data-cite-id="${id}">${text}</button>`;
  });
  html = html.replace(
    /<Callout\s+title="([^"]*)">([\s\S]*?)<\/Callout>/gi,
    '<div class="callout"><strong>$1</strong><div>$2</div></div>',
  );
  html = html.replace(/<Table>([\s\S]*?)<\/Table>/gi, '<table>$1</table>');
  html = html.replace(/<BarChart\s+data='([^']*)'\s*\/>/gi, (_, json) => {
    const spec = json.replace(/&apos;/g, "'");
    return `<canvas class="bar-chart" data-chart='${spec}' width="420" height="200"></canvas>`;
  });
  const lines = html.split('\n');
  const out = [];
  for (const line of lines) {
    const t = line.trim();
    if (!t) continue;
    if (t.startsWith('<')) {
      out.push(t);
    } else if (t.startsWith('- ')) {
      out.push(`<li>${t.slice(2)}</li>`);
    } else {
      out.push(`<p>${t}</p>`);
    }
  }
  return `<main class="card">${out.join('\n')}</main>`;
}

function markdownJsonToHtml(md) {
  let body = md;
  const blocks = [];
  body = body.replace(/```askpdf\s*([\s\S]*?)```/g, (_, json) => {
    const id = `block-${blocks.length}`;
    blocks.push(JSON.parse(json.trim()));
    return `\n<div data-askpdf-block="${id}"></div>\n`;
  });
  body = body.replace(/\[(src_[^\]]+)\]/g, (_, id) => {
    return `<button type="button" class="cite" data-cite-id="${id}">[${id}]</button>`;
  });
  const paras = body
    .split(/\n\n+/)
    .map((p) => p.trim())
    .filter(Boolean)
    .map((p) => {
      if (p.startsWith('# ')) return `<h1>${p.slice(2)}</h1>`;
      if (p.startsWith('## ')) return `<h2>${p.slice(3)}</h2>`;
      if (p.startsWith('<div')) return p;
      return `<p>${p.replace(/\n/g, ' ')}</p>`;
    })
    .join('\n');
  const boot = `
document.querySelectorAll('[data-askpdf-block]').forEach((el, i) => {
  const spec = ${JSON.stringify(blocks)}[i];
  if (!spec) return;
  if (spec.type === 'callout') {
    el.outerHTML = '<div class="callout"><strong>'+spec.title+'</strong><div>'+spec.body+'</div></div>';
  } else if (spec.type === 'table') {
    const rows = (spec.rows||[]).map(r=>'<tr>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('');
    el.outerHTML = '<table><tbody>'+rows+'</tbody></table>';
  } else if (spec.type === 'bar_chart') {
    el.innerHTML = '<canvas width="420" height="200"></canvas>';
    window.AskpdfKit.barChart(el.querySelector('canvas'), spec);
  }
});
`;
  return { html: `<main class="card">${paras}</main>`, extraBoot: boot };
}

function htmlDocument(bodyInner, extraBoot = '') {
  const boot = `
${HTML_KIT}
document.addEventListener('DOMContentLoaded', () => {
  window.AskpdfKit.mountCites(document.body);
  document.querySelectorAll('canvas.bar-chart').forEach((c) => {
    try { window.AskpdfKit.barChart(c, JSON.parse(c.getAttribute('data-chart'))); } catch (e) {}
  });
  ${extraBoot}
});
`;
  return `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'none'; connect-src 'none'; form-action 'none'; base-uri 'none';"/>
<style>${BASE_CSS}</style></head>
<body><div id="root">${bodyInner}</div><script>${boot}</script></body></html>`;
}

/**
 * @returns {Promise<{ html: string, error?: string }>}
 */
export async function renderCanvas(format, source, workDir) {
  try {
    if (format === 'tsx') {
      const bundle = await bundleTsx(source, workDir);
      return { html: wrapBundle(bundle) };
    }
    if (format === 'html') {
      if (source.includes('<html')) {
        if (!/AskpdfKit/i.test(source)) {
          return {
            html: source.replace(/<\/body>/i, `<script>${HTML_KIT}</script></body>`),
          };
        }
        return { html: source };
      }
      return { html: htmlDocument(source) };
    }
    if (format === 'mdx') {
      return { html: htmlDocument(mdxToHtml(source)) };
    }
    if (format === 'md_json') {
      const { html, extraBoot } = markdownJsonToHtml(source);
      return { html: htmlDocument(html, extraBoot) };
    }
    return { html: '', error: `unknown format ${format}` };
  } catch (e) {
    return { html: '', error: e.message || String(e) };
  }
}