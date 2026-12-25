/** Node-only Mermaid → SVG (not bundled into the CSP iframe runtime). */
import { Window } from 'happy-dom';
import { installHappyDomSvgLayoutShim } from './mermaid-happy-dom-shim.mjs';
import {
  mermaidSvgHasDrawableContent,
  normalizeMermaidSvgViewBox,
  sanitizeMermaidSvgMarkup,
} from './mermaid-svg-sanitize.mjs';
import { sanitizeMermaidChart } from './mermaid-sanitize.mjs';

let mermaidApi;
let renderSerial = Promise.resolve();

function ensureDom() {
  if (globalThis.__ASKPDF_MERMAID_DOM__) return;
  const w = new Window();
  if (!w.CSSStyleSheet) {
    w.CSSStyleSheet = class CSSStyleSheet {
      constructor() {
        this.cssRules = [];
      }
      replaceSync() {}
    };
  }
  installHappyDomSvgLayoutShim(w);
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
      // happy-dom HTML parsing strips <style> children under strict security.
      // Render unsanitized diagram DOM, then apply XML-safe post-sanitization.
      securityLevel: 'loose',
      theme: 'neutral',
      fontFamily: 'system-ui, sans-serif',
      flowchart: { htmlLabels: false },
    });
    mermaidApi = mermaid;
  }
  return mermaidApi;
}

function finalizeMermaidSvg(svg) {
  const windowRef = globalThis.__ASKPDF_MERMAID_DOM__;
  const sanitized = sanitizeMermaidSvgMarkup(svg, { window: windowRef });
  const laidOut = normalizeMermaidSvgViewBox(sanitized, { window: windowRef });
  if (!mermaidSvgHasDrawableContent(laidOut)) {
    throw new Error('mermaid_svg_empty');
  }
  return laidOut;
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
      const raw = typeof out === 'string' ? out : out?.svg;
      if (!raw || typeof raw !== 'string' || !/<svg[\s>]/i.test(raw)) {
        return { ok: false, error: 'mermaid produced no svg', svg: '' };
      }
      const svg = finalizeMermaidSvg(raw);
      return { ok: true, svg, error: null };
    } catch (err) {
      return { ok: false, error: err?.message || String(err), svg: '' };
    }
  };
  renderSerial = renderSerial.then(run, run);
  return renderSerial;
}