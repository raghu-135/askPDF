import React, { useCallback, useEffect, useMemo, useRef } from 'react';
import { Alert, Box } from '@mui/material';
import type { CanvasSpecV2 } from '../../lib/canvas-spec';

const CITE_MESSAGE_TYPE = 'askpdf-canvas-cite';

function buildSrcDoc(spec: CanvasSpecV2): string {
  const escaped = spec.source
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');
  const citeButtons = (spec.citations || [])
    .map(
      (cite) =>
        `<button type="button" class="cite" data-cite-id="${cite.cite_id}">${cite.label}</button>`,
    )
    .join(' ');
  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none';" />
<style>
body { font-family: system-ui, sans-serif; margin: 12px; color: #1a1a1a; line-height: 1.5; }
pre { white-space: pre-wrap; word-break: break-word; }
.cite { background: #e8f0fe; border: none; color: #1a56db; cursor: pointer; text-decoration: underline; font: inherit; margin: 0 2px; }
.card { border: 1px solid #ddd; border-radius: 8px; padding: 12px; margin-top: 8px; }
</style>
</head>
<body>
<article class="card"><pre>${escaped}</pre></article>
<footer>${citeButtons}</footer>
<script>
document.querySelectorAll('.cite').forEach(function(btn) {
  btn.addEventListener('click', function() {
    parent.postMessage({ type: '${CITE_MESSAGE_TYPE}', citeId: btn.getAttribute('data-cite-id') }, '*');
  });
});
window.addEventListener('error', function(ev) {
  parent.postMessage({ type: 'askpdf-canvas-error', message: String(ev.message || 'render error') }, '*');
});
</script>
</body>
</html>`;
}

export default function CanvasSandboxFrame({
  spec,
  onCiteClick,
  renderError,
}: {
  spec: CanvasSpecV2;
  onCiteClick?: (citeId: string) => void;
  renderError?: string | null;
}) {
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const srcDoc = useMemo(() => buildSrcDoc(spec), [spec]);

  const onMessage = useCallback(
    (event: MessageEvent) => {
      const frame = iframeRef.current?.contentWindow;
      if (!frame || event.source !== frame) return;
      const data = event.data;
      if (!data || typeof data !== 'object') return;
      if (data.type === CITE_MESSAGE_TYPE && typeof data.citeId === 'string') {
        onCiteClick?.(data.citeId);
      }
    },
    [onCiteClick],
  );

  useEffect(() => {
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, [onMessage]);

  if (renderError) {
    return (
      <Alert severity="error" sx={{ m: 2 }}>
        {renderError}
      </Alert>
    );
  }

  return (
    <Box sx={{ height: '100%', minHeight: 240 }}>
      <iframe
        ref={iframeRef}
        title={spec.title}
        sandbox="allow-scripts"
        srcDoc={srcDoc}
        style={{ border: 0, width: '100%', height: '100%' }}
      />
    </Box>
  );
}