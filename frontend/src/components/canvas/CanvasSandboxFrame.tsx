import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Box, CircularProgress } from '@mui/material';
import type { CanvasSpecV2 } from '../../lib/canvas-spec';

const CITE_MESSAGE_TYPE = 'askpdf-canvas-cite';
const ERROR_MESSAGE_TYPE = 'askpdf-canvas-error';

function escapeScriptClose(script: string): string {
  return script.replace(/<\/script/gi, '<\\/script');
}

function buildBootScript(spec: CanvasSpecV2): string {
  const payload = JSON.stringify({ format: spec.format, source: spec.source });
  return escapeScriptClose(
    `try { window.__ASKPDF_CANVAS__.mount(${payload}); } catch (e) { window.parent.postMessage({ type: '${ERROR_MESSAGE_TYPE}', message: String(e && e.message || e) }, '*'); }`,
  );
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
  const [shellHtml, setShellHtml] = useState<string | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoadError(null);
    fetch('/canvas-sandbox/shell.html')
      .then((res) => {
        if (!res.ok) throw new Error(`canvas runtime unavailable (${res.status})`);
        return res.text();
      })
      .then((html) => {
        if (!cancelled) setShellHtml(html);
      })
      .catch((err: Error) => {
        if (!cancelled) setLoadError(err.message || 'Failed to load canvas runtime');
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const srcDoc = useMemo(() => {
    if (!shellHtml) return null;
    const boot = `<script>${buildBootScript(spec)}</script>`;
    if (shellHtml.includes('</body>')) {
      return shellHtml.replace('</body>', `${boot}</body>`);
    }
    return `${shellHtml}${boot}`;
  }, [shellHtml, spec]);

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

  if (loadError) {
    return (
      <Alert severity="error" sx={{ m: 2 }}>
        {loadError}
      </Alert>
    );
  }

  if (!srcDoc) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', alignItems: 'center', minHeight: 240 }}>
        <CircularProgress size={28} />
      </Box>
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