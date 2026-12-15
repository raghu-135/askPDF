import React, { Component, type ErrorInfo, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import SampleResearchCanvas from './sample-canvas.tsx';

class CanvasErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    const message = error.message;
    window.dispatchEvent(
      new CustomEvent('askpdf-canvas-error', {
        detail: { message, stack: info.componentStack },
      }),
    );
    window.parent.postMessage({ type: 'askpdf-canvas-error', message }, window.location.origin);
  }

  render() {
    if (this.state.error) {
      return (
        <div role="alert" className="canvas-error">
          Canvas failed: {this.state.error.message}
        </div>
      );
    }
    return this.props.children;
  }
}

function mount() {
  window.addEventListener('error', (ev) => {
    window.parent.postMessage(
      { type: 'askpdf-canvas-error', message: ev.message || 'unknown error' },
      window.location.origin,
    );
  });
  window.addEventListener('unhandledrejection', (ev) => {
    const message = ev.reason instanceof Error ? ev.reason.message : String(ev.reason);
    window.parent.postMessage({ type: 'askpdf-canvas-error', message }, window.location.origin);
  });

  const host = document.getElementById('shadow-host');
  if (!host) throw new Error('missing #shadow-host');
  const shadow = host.attachShadow({ mode: 'open' });
  const mountPoint = document.createElement('div');
  const style = document.createElement('style');
  style.textContent = `
    .card { border: 1px solid #ccc; border-radius: 8px; padding: 12px 16px; font-family: system-ui, sans-serif; }
    .cite { background: #e8f0fe; border: none; color: #1a56db; cursor: pointer; text-decoration: underline; font: inherit; }
    .canvas-error { color: #b42318; border: 1px solid #fecdca; padding: 12px; border-radius: 8px; }
  `;
  shadow.append(style, mountPoint);

  createRoot(mountPoint).render(
    <CanvasErrorBoundary>
      <SampleResearchCanvas />
    </CanvasErrorBoundary>,
  );

  const status = document.getElementById('parent-status');
  if (status) status.textContent = 'shadow canvas mounted';

  const emit = (msg: Record<string, unknown>) => window.parent.postMessage(msg, '*');

  shadow.addEventListener('click', (ev) => {
    const target = ev.composedPath()[0];
    if (!(target instanceof HTMLElement)) return;
    if (target.id === 'probe-fetch') {
      fetch('https://example.com/')
        .then(() => emit({ type: 'askpdf-spike-probe', probe: 'fetch', ok: true }))
        .catch((err) =>
          emit({
            type: 'askpdf-spike-probe',
            probe: 'fetch',
            ok: false,
            message: String(err?.message || err),
          }),
        );
    }
    if (target.id === 'probe-top-nav') {
      try {
        window.top!.location.href = 'https://example.com/';
        emit({ type: 'askpdf-spike-probe', probe: 'top-nav', ok: true });
      } catch (err) {
        emit({
          type: 'askpdf-spike-probe',
          probe: 'top-nav',
          ok: false,
          message: String(err?.message || err),
        });
      }
    }
  });
}

mount();