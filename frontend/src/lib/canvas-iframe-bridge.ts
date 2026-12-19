export const CANVAS_CITE_MESSAGE_TYPE = 'askpdf-canvas-cite';
export const CANVAS_ERROR_MESSAGE_TYPE = 'askpdf-canvas-error';
export const CANVAS_OPEN_URL_MESSAGE_TYPE = 'askpdf-canvas-open-url';
export const CANVAS_THEME_MESSAGE_TYPE = 'askpdf-canvas-theme';
export const CANVAS_FOLLOWUP_MESSAGE_TYPE = 'askpdf-canvas-followup';
export const CANVAS_PRINT_HTML_MESSAGE_TYPE = 'askpdf-canvas-print-html';

export type CanvasThemeMode = 'light' | 'dark';

export type CanvasFollowUpPayload = {
  sectionTitle: string;
  excerpt: string;
};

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
  onFollowUp?: (payload: CanvasFollowUpPayload) => void;
  onPrintHtml?: (payload: { title: string; html: string }) => void;
};

export function postCanvasThemeToFrame(
  frameWindow: Window | null | undefined,
  mode: CanvasThemeMode,
): void {
  if (!frameWindow) return;
  frameWindow.postMessage({ type: CANVAS_THEME_MESSAGE_TYPE, mode }, '*');
}

export function requestCanvasPrintHtmlFromFrame(frameWindow: Window | null | undefined): void {
  if (!frameWindow) return;
  frameWindow.postMessage({ type: 'askpdf-canvas-request-print-html' }, '*');
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object';
}

export function handleCanvasIframeMessage(
  event: MessageEvent,
  frameWindow: Window | null | undefined,
  handlers: CanvasIframeMessageHandlers,
): boolean {
  if (!frameWindow || event.source !== frameWindow) {
    return false;
  }
  const data = event.data;
  if (!isRecord(data) || typeof data.type !== 'string') {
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
  if (data.type === CANVAS_FOLLOWUP_MESSAGE_TYPE) {
    const sectionTitle = typeof data.sectionTitle === 'string' ? data.sectionTitle : '';
    const excerpt = typeof data.excerpt === 'string' ? data.excerpt : '';
    handlers.onFollowUp?.({ sectionTitle, excerpt });
    return true;
  }
  if (data.type === CANVAS_PRINT_HTML_MESSAGE_TYPE) {
    const title = typeof data.title === 'string' ? data.title : '';
    const html = typeof data.html === 'string' ? data.html : '';
    if (html) handlers.onPrintHtml?.({ title, html });
    return true;
  }
  return false;
}

/** Inline script injected before the iframe runtime so opaque-origin storage access does not throw. */
export const CANVAS_STORAGE_SHIM_SCRIPT = `(function(){try{var probe=window.localStorage;}catch(e){var bag={};var mem={getItem:function(k){return Object.prototype.hasOwnProperty.call(bag,k)?String(bag[k]):null;},setItem:function(k,v){bag[k]=String(v);},removeItem:function(k){delete bag[k];},clear:function(){bag={};},key:function(i){return Object.keys(bag)[i]||null;}};try{Object.defineProperty(mem,"length",{get:function(){return Object.keys(bag).length;}});Object.defineProperty(window,"localStorage",{get:function(){return mem;},configurable:true});Object.defineProperty(window,"sessionStorage",{get:function(){return mem;},configurable:true});}catch(err){}}})();`;