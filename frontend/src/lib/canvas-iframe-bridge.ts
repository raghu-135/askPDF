export const CANVAS_CITE_MESSAGE_TYPE = 'askpdf-canvas-cite';
export const CANVAS_ERROR_MESSAGE_TYPE = 'askpdf-canvas-error';
export const CANVAS_OPEN_URL_MESSAGE_TYPE = 'askpdf-canvas-open-url';

export function openExternalCanvasUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return false;
    }
    window.open(parsed.href, '_blank', 'noopener,noreferrer');
    return true;
  } catch {
    return false;
  }
}

export type CanvasIframeMessageHandlers = {
  onCiteClick?: (citeId: string) => void;
  onOpenUrl?: (url: string) => void;
};

export function handleCanvasIframeMessage(
  event: MessageEvent,
  frameWindow: Window | null | undefined,
  handlers: CanvasIframeMessageHandlers,
): boolean {
  if (!frameWindow || event.source !== frameWindow) {
    return false;
  }
  const data = event.data;
  if (!data || typeof data !== 'object') {
    return false;
  }
  if (data.type === CANVAS_CITE_MESSAGE_TYPE && typeof data.citeId === 'string') {
    handlers.onCiteClick?.(data.citeId);
    return true;
  }
  if (data.type === CANVAS_OPEN_URL_MESSAGE_TYPE && typeof data.url === 'string') {
    const url = data.url.trim();
    if (/^https?:\/\//i.test(url)) {
      handlers.onOpenUrl?.(url);
      if (!handlers.onOpenUrl) {
        openExternalCanvasUrl(url);
      }
    }
    return true;
  }
  return false;
}