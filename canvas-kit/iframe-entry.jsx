import React, { Component } from 'react';
import { createRoot } from 'react-dom/client';
import * as jsxRuntime from 'react/jsx-runtime';
import { ASKPDF_CANVAS_KIT } from './kit.jsx';

const ERROR_TYPE = 'askpdf-canvas-error';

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
}

window.__ASKPDF_CANVAS__ = { renderComponent };

window.addEventListener('error', (ev) => {
  emit({ type: ERROR_TYPE, message: ev.message || 'unknown error' });
});
window.addEventListener('unhandledrejection', (ev) => {
  const message = ev.reason instanceof Error ? ev.reason.message : String(ev.reason);
  emit({ type: ERROR_TYPE, message });
});