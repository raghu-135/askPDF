import type { DocumentCanvasCitationTarget } from './canvas-spec';

const toSentenceId = (value: unknown): number | null => {
  if (typeof value === 'number' && Number.isInteger(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isInteger(parsed)) return parsed;
  }
  return null;
};

export const citationHighlightIds = (target: DocumentCanvasCitationTarget): number[] => {
  if (target.sentenceIds?.length) {
    const ids = target.sentenceIds
      .map((value) => toSentenceId(value))
      .filter((value): value is number => value != null);
    if (ids.length) return ids;
  }
  const sentenceId = toSentenceId(target.sentenceId);
  if (sentenceId != null) {
    return [sentenceId];
  }
  return [];
};

export const normalizeFileHash = (value: string): string => value.trim().toLowerCase();

export const documentCitationKey = (
  fileHash: string,
  sentenceIds?: Array<number | string> | null,
  sentenceId?: number | string | null,
  page?: number | null,
): string => {
  const ids = citationHighlightIds({
    fileHash,
    sentenceIds: sentenceIds
      ?.map(toSentenceId)
      .filter((value): value is number => value != null),
    sentenceId: toSentenceId(sentenceId),
    play: false,
  });
  if (!ids.length && page != null && Number.isInteger(page) && page > 0) {
    return `${normalizeFileHash(fileHash)}:page:${page}`;
  }
  return `${normalizeFileHash(fileHash)}:${ids.join(',')}`;
};

export const isPageOnlyCitationTarget = (target: DocumentCanvasCitationTarget): boolean => (
  citationHighlightIds(target).length === 0
  && target.page != null
  && Number.isInteger(target.page)
  && target.page > 0
);

export const shouldPreserveCitationHighlight = (
  pending: DocumentCanvasCitationTarget | null,
  documentTab: { fileHash: string } | null | undefined,
): boolean => Boolean(
  pending
  && documentTab
  && normalizeFileHash(pending.fileHash) === normalizeFileHash(documentTab.fileHash),
);

/** Nested document tabs re-fire onActiveChange when the workspace mounts; do not clear highlights for the same tab. */
export const shouldClearPdfHighlightOnDocumentActivate = (
  previousDocumentId: string | null,
  nextDocumentId: string,
  pending: DocumentCanvasCitationTarget | null,
  documentTab: { fileHash: string } | null | undefined,
): boolean => {
  if (shouldPreserveCitationHighlight(pending, documentTab)) {
    return false;
  }
  return previousDocumentId !== nextDocumentId;
};
