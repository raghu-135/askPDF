import { API_BASE } from './api-config';

const FIGURE_CACHE_MAX = 48;
const figureDataUrlCache = new Map<string, string>();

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

export function rememberFigureDataUrl(key: string, dataUrl: string): void {
  if (figureDataUrlCache.has(key)) {
    figureDataUrlCache.delete(key);
  }
  figureDataUrlCache.set(key, dataUrl);
  while (figureDataUrlCache.size > FIGURE_CACHE_MAX) {
    const oldest = figureDataUrlCache.keys().next().value;
    if (!oldest) break;
    figureDataUrlCache.delete(oldest);
  }
}

export async function fetchThreadFigureDataUrl(
  threadId: string,
  payload: CanvasFigureRequestPayload,
): Promise<{ dataUrl: string; page?: number; width?: number; height?: number }> {
  const key = cacheKey(threadId, payload);
  const cached = figureDataUrlCache.get(key);
  if (cached) {
    return { dataUrl: cached, page: payload.page };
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
  rememberFigureDataUrl(key, dataUrl);
  const width = Number(response.headers.get('X-AskPDF-Render-Width') || '') || undefined;
  const height = Number(response.headers.get('X-AskPDF-Render-Height') || '') || undefined;
  const pageHeader = Number(response.headers.get('X-AskPDF-Render-Page') || '') || undefined;
  return {
    dataUrl,
    width,
    height,
    page: pageHeader || payload.page,
  };
}