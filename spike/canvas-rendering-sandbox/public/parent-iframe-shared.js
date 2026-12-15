function appendCiteLog(entry) {
  const el = document.getElementById('cite-log');
  if (!el) return;
  el.textContent = el.textContent ? `${el.textContent}; ${entry}` : entry;
}

function trustedMessageSource(ev, frame, expectedOrigin) {
  if (frame?.contentWindow && ev.source === frame.contentWindow) {
    return true;
  }
  if (expectedOrigin && ev.origin === expectedOrigin) {
    return true;
  }
  return ev.source === window;
}

function initIframeParent({ frameId, srcdocUrl, expectedOrigin }) {
  const frame = frameId ? document.getElementById(frameId) : null;

  window.addEventListener('message', (ev) => {
    if (!trustedMessageSource(ev, frame, expectedOrigin)) return;
    const data = ev.data;
    if (!data || typeof data !== 'object') return;
    if (data.type === 'askpdf-cite' && data.id) {
      appendCiteLog(data.id);
    }
    if (data.type === 'askpdf-spike-probe') {
      appendCiteLog(`probe:${data.probe}:${data.ok ? 'ok' : 'blocked'}`);
    }
    if (data.type === 'askpdf-canvas-error') {
      appendCiteLog(`error:${data.message}`);
    }
  });

  if (srcdocUrl && frame) {
    fetch(srcdocUrl)
      .then((r) => r.text())
      .then((html) => {
        frame.srcdoc = html;
      })
      .catch((err) => {
        document.getElementById('parent-health').textContent = `Parent load failed: ${err}`;
      });
  }
}

window.initIframeParent = initIframeParent;