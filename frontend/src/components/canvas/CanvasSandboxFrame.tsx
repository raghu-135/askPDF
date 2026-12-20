import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Box, CircularProgress } from '@mui/material';
import type { CanvasSpecV2 } from '../../lib/canvas-spec';
import {
  CANVAS_ERROR_MESSAGE_TYPE,
  CANVAS_STORAGE_SHIM_SCRIPT,
  type CanvasThemeMode,
  handleCanvasIframeMessage,
  openExternalCanvasUrl,
  postCanvasThemeToFrame,
  requestCanvasPrintHtmlFromFrame,
} from '../../lib/canvas-iframe-bridge';

function escapeScriptClose(script: string): string {
  return script.replace(/<\/script/gi, '<\\/script');
}

function buildBootScript(spec: CanvasSpecV2): string | null {
  const compiled = spec.compiled_script?.trim();
  if (!compiled) return null;
  return escapeScriptClose(
    `try { ${compiled} } catch (e) { window.parent.postMessage({ type: '${CANVAS_ERROR_MESSAGE_TYPE}', message: String(e && e.message || e) }, '*'); }`,
  );
}

export default function CanvasSandboxFrame({
  spec,
  themeMode = 'light',
  onCiteClick,
  onFollowUp,
  onPrintHtml,
  printRequestId = 0,
  renderError,
}: {
  spec: CanvasSpecV2;
  themeMode?: CanvasThemeMode;
  onCiteClick?: (citeId: string) => void;
  onFollowUp?: (payload: { sectionTitle: string; excerpt: string }) => void;
  onPrintHtml?: (payload: { title: string; html: string }) => void;
  /** Increment to request a fresh HTML snapshot from the iframe for PDF export. */
  printRequestId?: number;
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

  const bootScript = useMemo(() => buildBootScript(spec), [spec]);

  const citeCatalogScript = useMemo(() => {
    const catalog = Object.fromEntries(
      (spec.citations ?? []).map((cite) => [cite.cite_id, { label: cite.label, title: cite.label }]),
    );
    return `<script>window.__ASKPDF_CITE_CATALOG__=${JSON.stringify(catalog)};</script>`;
  }, [spec.citations]);

  const storageShimScript = useMemo(
    () => `<script>${escapeScriptClose(CANVAS_STORAGE_SHIM_SCRIPT)}</script>`,
    [],
  );

  const srcDoc = useMemo(() => {
    if (!shellHtml || !bootScript) return null;
    const boot = `${citeCatalogScript}<script>${bootScript}</script>`;
    let doc = shellHtml.includes('<body>')
      ? shellHtml.replace('<body>', `<body>${storageShimScript}`)
      : `${storageShimScript}${shellHtml}`;
    if (doc.includes('</body>')) {
      return doc.replace('</body>', `${boot}</body>`);
    }
    return `${doc}${boot}`;
  }, [bootScript, citeCatalogScript, shellHtml, storageShimScript]);

  const onMessage = useCallback(
    (event: MessageEvent) => {
      handleCanvasIframeMessage(event, iframeRef.current?.contentWindow, {
        onCiteClick,
        onOpenUrl: openExternalCanvasUrl,
        onFollowUp,
        onPrintHtml,
      });
    },
    [onCiteClick, onFollowUp, onPrintHtml],
  );

  useEffect(() => {
    window.addEventListener('message', onMessage);
    return () => window.removeEventListener('message', onMessage);
  }, [onMessage]);

  useEffect(() => {
    postCanvasThemeToFrame(iframeRef.current?.contentWindow, themeMode);
  }, [themeMode, srcDoc]);

  useEffect(() => {
    if (printRequestId <= 0) return;
    requestCanvasPrintHtmlFromFrame(iframeRef.current?.contentWindow);
  }, [printRequestId]);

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

  if (!bootScript) {
    return (
      <Alert severity="error" sx={{ m: 2 }}>
        Canvas is missing a compiled render script. Re-create or rewrite this canvas to refresh it.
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