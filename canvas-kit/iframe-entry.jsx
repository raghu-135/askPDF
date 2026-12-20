import React, { Component } from 'react';
import { createRoot } from 'react-dom/client';
import * as jsxRuntime from 'react/jsx-runtime';
import { serializeCanvasRootPrintHtml, sectionHeadingTitle } from './canvas-print.mjs';
import { ASKPDF_CANVAS_KIT } from './kit.jsx';

const ERROR_TYPE = 'askpdf-canvas-error';
const THEME_TYPE = 'askpdf-canvas-theme';
const FOLLOWUP_TYPE = 'askpdf-canvas-followup';
const PRINT_HTML_TYPE = 'askpdf-canvas-print-html';
const PRINT_REQUEST_TYPE = 'askpdf-canvas-request-print-html';

window.__ASKPDF_REACT__ = React;
window.__ASKPDF_JSX__ = jsxRuntime;
window.__ASKPDF_KIT__ = ASKPDF_CANVAS_KIT;

function emit(msg) {
  try {
    window.parent.postMessage(msg, '*');
  } catch {
    /* ignore */
  }
}

function applyThemeMode(mode) {
  const resolved = mode === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', resolved);
}

function excerptForHeading(heading) {
  const chunks = [];
  let node = heading.nextElementSibling;
  while (node && !/^H[1-3]$/.test(node.tagName)) {
    if (node.textContent) chunks.push(node.textContent.trim());
    if (chunks.join(' ').length > 500) break;
    node = node.nextElementSibling;
  }
  return chunks.join(' ').replace(/\s+/g, ' ').slice(0, 400);
}

function decorateSectionHeadings(root) {
  if (!root) return;
  const headings = root.querySelectorAll('h2, h3');
  headings.forEach((heading) => {
    if (heading.dataset.askpdfFollowup === '1') return;
    heading.dataset.askpdfFollowup = '1';
    heading.classList.add('askpdf-section-heading');
    const sectionTitle = sectionHeadingTitle(heading);
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'askpdf-section-followup';
    button.textContent = 'Ask follow-up';
    button.setAttribute('aria-label', `Ask a follow-up about ${sectionTitle || 'this section'}`);
    button.addEventListener('click', (event) => {
      event.preventDefault();
      event.stopPropagation();
      emit({
        type: FOLLOWUP_TYPE,
        sectionTitle,
        excerpt: excerptForHeading(heading),
      });
    });
    heading.appendChild(button);
  });
}

function observeCanvasRoot(root) {
  decorateSectionHeadings(root);
  const observer = new MutationObserver(() => decorateSectionHeadings(root));
  observer.observe(root, { childList: true, subtree: true });
}

class CanvasErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error) {
    emit({ type: ERROR_TYPE, message: error?.message || String(error) });
  }

  render() {
    if (this.state.error) {
      return (
        <div role="alert" className="askpdf-canvas-fatal">
          Canvas failed to render: {this.state.error.message}
        </div>
      );
    }
    return this.props.children;
  }
}

let root;

function renderComponent(CanvasComponent) {
  const rootEl = document.getElementById('root');
  if (!rootEl) throw new Error('missing #root');
  if (!root) root = createRoot(rootEl);
  if (typeof CanvasComponent !== 'function') {
    throw new Error('canvas component is invalid');
  }
  root.render(
    React.createElement(CanvasErrorBoundary, null, React.createElement(CanvasComponent)),
  );
  window.requestAnimationFrame(() => observeCanvasRoot(rootEl));
}

window.__ASKPDF_CANVAS__ = { renderComponent };

window.addEventListener('message', (event) => {
  const data = event.data;
  if (!data || typeof data !== 'object') return;
  if (data.type === THEME_TYPE) {
    applyThemeMode(data.mode);
    return;
  }
  if (data.type === PRINT_REQUEST_TYPE) {
    const rootEl = document.getElementById('root');
  if (!rootEl) return;
    const titleEl = rootEl.querySelector('h1');
    emit({
      type: PRINT_HTML_TYPE,
      title: titleEl?.textContent?.trim() || document.title || 'Research canvas',
      html: serializeCanvasRootPrintHtml(rootEl),
    });
  }
});

applyThemeMode('light');

window.addEventListener('error', (ev) => {
  const message = ev.message || 'unknown error';
  if (/localStorage|sessionStorage|SecurityError/i.test(message)) return;
  emit({ type: ERROR_TYPE, message });
});
window.addEventListener('unhandledrejection', (ev) => {
  const message = ev.reason instanceof Error ? ev.reason.message : String(ev.reason);
  if (/localStorage|sessionStorage|SecurityError/i.test(message)) return;
  emit({ type: ERROR_TYPE, message });
});