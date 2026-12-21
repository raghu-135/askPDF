import { API_BASE } from './api-config.ts';

const FIGURE_CACHE_MAX = 48;

export type CanvasFigureRenderResult = {
  dataUrl: string;
  page?: number;
  width?: number;
  height?: number;
};

const figureRenderCache = new Map<string, CanvasFigureRenderResult>();

export type CanvasFigureRequestPayload = {
  requestId: string;
  documentId: string;
  assetId?: string;
  page?: number;
  region?: string;
};

function cacheKey(threadId: string, payload: CanvasFigureRequestPayload): string {
  return [
    threadId,
    payload.documentId,
    payload.assetId || '',
    payload.page ?? '',
    payload.region || '',
  ].join('|');
}

export function rememberFigureRender(key: string, rendered: CanvasFigureRenderResult): void {
  if (figureRenderCache.has(key)) {
    figureRenderCache.delete(key);
  }
  figureRenderCache.set(key, rendered);
  while (figureRenderCache.size > FIGURE_CACHE_MAX) {
    const oldest = figureRenderCache.keys().next().value;
    if (!oldest) break;
    figureRenderCache.delete(oldest);
  }
}

export function resetFigureRenderCacheForTests(): void {
  figureRenderCache.clear();
}

export async function fetchThreadFigureDataUrl(
  threadId: string,
  payload: CanvasFigureRequestPayload,
): Promise<CanvasFigureRenderResult> {
  const key = cacheKey(threadId, payload);
  const cached = figureRenderCache.get(key);
  if (cached) {
    return cached;
  }
  const params = new URLSearchParams();
  if (payload.assetId) params.set('asset_id', payload.assetId);
  if (payload.page != null) params.set('page', String(payload.page));
  if (payload.region) params.set('region', payload.region);
  const query = params.toString();
  const url = `${API_BASE}/api/threads/${threadId}/files/${encodeURIComponent(payload.documentId)}/render${query ? `?${query}` : ''}`;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Figure render failed (${response.status})`);
  }
  const blob = await response.blob();
  const buffer = await blob.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let index = 0; index < bytes.length; index += 1) {
    binary += String.fromCharCode(bytes[index]);
  }
  const dataUrl = `data:image/png;base64,${btoa(binary)}`;
  const width = Number(response.headers.get('X-AskPDF-Render-Width') || '') || undefined;
  const height = Number(response.headers.get('X-AskPDF-Render-Height') || '') || undefined;
  const pageHeader = Number(response.headers.get('X-AskPDF-Render-Page') || '') || undefined;
  const rendered: CanvasFigureRenderResult = {
    dataUrl,
    width,
    height,
    page: pageHeader || payload.page,
  };
  rememberFigureRender(key, rendered);
  return rendered;
}
