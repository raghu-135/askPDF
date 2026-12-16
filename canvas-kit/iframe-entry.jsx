import React, { Component } from 'react';
import { createRoot } from 'react-dom/client';
import { compileCanvasComponent } from './compile-browser.mjs';

const ERROR_TYPE = 'askpdf-canvas-error';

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

function Fatal({ message }) {
  return (
    <div role="alert" className="askpdf-canvas-fatal">
      {message}
    </div>
  );
}

function mount(payload) {
  const rootEl = document.getElementById('root');
  if (!rootEl) throw new Error('missing #root');
  const root = createRoot(rootEl);
  let element;
  try {
    const format = payload?.format;
    const source = payload?.source;
    if (!format || !source) throw new Error('missing canvas payload');
    const Component = compileCanvasComponent(format, source);
    element = React.createElement(Component);
  } catch (err) {
    element = React.createElement(Fatal, { message: err.message || String(err) });
    emit({ type: ERROR_TYPE, message: err.message || String(err) });
  }
  root.render(React.createElement(CanvasErrorBoundary, null, element));
}

window.__ASKPDF_CANVAS__ = { mount };

window.addEventListener('error', (ev) => {
  emit({ type: ERROR_TYPE, message: ev.message || 'unknown error' });
});
window.addEventListener('unhandledrejection', (ev) => {
  const message = ev.reason instanceof Error ? ev.reason.message : String(ev.reason);
  emit({ type: ERROR_TYPE, message });
});