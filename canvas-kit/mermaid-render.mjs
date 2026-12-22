/** Node-only Mermaid → SVG (not bundled into the CSP iframe runtime). */
import { Window } from 'happy-dom';
import createDOMPurify from 'dompurify';
import { sanitizeMermaidChart } from './mermaid-sanitize.mjs';

let mermaidApi;
let renderSerial = Promise.resolve();

function ensureDom() {
  if (globalThis.__ASKPDF_MERMAID_DOM__) return;
  const w = new Window();
  w.DOMPurify = createDOMPurify(w);
  if (!w.CSSStyleSheet) {
    w.CSSStyleSheet = class CSSStyleSheet {
      constructor() {
        this.cssRules = [];
      }
      replaceSync() {}
    };
  }
  globalThis.window = w;
  globalThis.document = w.document;
  globalThis.CSSStyleSheet = w.CSSStyleSheet;
  globalThis.__ASKPDF_MERMAID_DOM__ = w;
}

async function getMermaid() {
  if (!mermaidApi) {
    ensureDom();
    const mermaid = (await import('mermaid')).default;
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'strict',
      theme: 'neutral',
      fontFamily: 'system-ui, sans-serif',
    });
    mermaidApi = mermaid;
  }
  return mermaidApi;
}

export async function renderMermaidSvg(chart) {
  const definition = sanitizeMermaidChart(String(chart || '').trim());
  if (!definition) {
    return { ok: false, error: 'empty mermaid chart', svg: '' };
  }
  const run = async () => {
    try {
      const mermaid = await getMermaid();
      const id = `askpdf-mmd-${Math.random().toString(36).slice(2, 10)}`;
      const out = await mermaid.mermaidAPI.render(id, definition);
      const svg = typeof out === 'string' ? out : out?.svg;
      if (!svg || typeof svg !== 'string') {
        return { ok: false, error: 'mermaid produced no svg', svg: '' };
      }
      return { ok: true, svg, error: null };
    } catch (err) {
      return { ok: false, error: err?.message || String(err), svg: '' };
    }
  };
  renderSerial = renderSerial.then(run, run);
  return renderSerial;
}