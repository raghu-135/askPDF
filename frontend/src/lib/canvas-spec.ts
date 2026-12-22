export const RESEARCH_CANVAS_TAB_ID = 'research-canvas-tab';

export type CanvasCitationKind = 'document' | 'web' | 'memory' | 'conversation';

export type CanvasCitation = {
  kind: CanvasCitationKind;
  label: string;
  file_hash?: string | null;
  sentence_id?: number | null;
  sentence_ids?: number[] | null;
  url?: string | null;
  memory_id?: string | null;
  message_id?: string | null;
};

export type CanvasAuthoringFormat = 'mdx' | 'tsx';

export type CanvasCitationV2 = {
  cite_id: string;
  kind: CanvasCitationKind;
  label: string;
  file_hash?: string | null;
  sentence_id?: number | null;
  url?: string | null;
  memory_id?: string | null;
  message_id?: string | null;
};

export type CanvasSpecV2 = {
  schema_version: 2;
  format: CanvasAuthoringFormat;
  title: string;
  source: string;
  compiled_script: string;
  citations?: CanvasCitationV2[];
};

export type ThreadCanvasRecord = {
  id: string;
  requested_id?: string | null;
  thread_id: string;
  chat_turn_id?: string | null;
  title: string;
  status?: 'ok' | 'invalid_canvas' | 'unsupported_canvas';
  spec: CanvasSpecV2 | null;
  canvas_error?: { code: string; message: string } | null;
  supersedes_id?: string | null;
  created_at: string;
  current: boolean;
};

export function isCanvasSpecV2(spec: CanvasSpecV2 | null | undefined): spec is CanvasSpecV2 {
  return Boolean(spec && spec.schema_version === 2);
}

export type CanvasRef = {
  id: string;
  title: string;
};

export type DocumentCanvasCitationTarget = {
  fileHash: string;
  sentenceId: number | null;
  /** Highlight every cited catalog id (e.g. retrieval chunk members). */
  sentenceIds?: number[];
  /** Scroll the PDF viewer to this 1-indexed page when no sentence highlight is available. */
  page?: number | null;
  /** When false, open and highlight the sentence without starting TTS. */
  play?: boolean;
};

export const documentCitationTarget = (
  citation: CanvasCitation | CanvasCitationV2,
): DocumentCanvasCitationTarget | null => {
  if (citation.kind !== 'document' || !citation.file_hash) return null;
  const coerceId = (value: unknown): number | null => {
    if (typeof value === 'number' && Number.isInteger(value)) return value;
    if (typeof value === 'string' && value.trim() !== '') {
      const parsed = Number(value);
      if (Number.isInteger(parsed)) return parsed;
    }
    return null;
  };
  const sentenceId = coerceId(citation.sentence_id);
  const explicitIds = 'sentence_ids' in citation && Array.isArray(citation.sentence_ids)
    ? citation.sentence_ids.map((value) => coerceId(value)).filter((value): value is number => value != null)
    : [];
  const sentenceIds = explicitIds.length > 0
    ? explicitIds
    : (sentenceId != null ? [sentenceId] : undefined);
  return {
    fileHash: citation.file_hash,
    sentenceId: sentenceId ?? (sentenceIds?.[0] ?? null),
    sentenceIds,
    play: false,
  };
};