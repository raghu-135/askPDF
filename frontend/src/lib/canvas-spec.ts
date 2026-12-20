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

export type CanvasStatBlock = {
  type: 'stat';
  value: string;
  label: string;
  tone?: 'neutral' | 'info' | 'warning';
};

export type EvidenceCellTone = 'supported' | 'contradicted' | 'partial' | 'absent';

export type CanvasTableCell = string | { text: string; tone?: EvidenceCellTone };

export type CanvasTableBlock = {
  type: 'table';
  caption?: string | null;
  headers: string[];
  rows: CanvasTableCell[][];
};

export type CanvasCalloutBlock = {
  type: 'callout';
  tone: 'info' | 'warning';
  title: string;
  body: string;
};

export type CanvasMarkdownBlock = {
  type: 'markdown';
  text: string;
};

export type CanvasSourcesBlock = {
  type: 'sources';
  title?: string;
  citations: CanvasCitation[];
};

export type DagEdgeRelation = 'supports' | 'contradicts' | 'precedes';

export type CanvasDagBlock = {
  type: 'dag';
  title?: string | null;
  nodes: Array<{ id: string; label: string }>;
  edges: Array<{ source: string; target: string; relation?: DagEdgeRelation | null }>;
};

export type CanvasQuoteBlock = {
  type: 'quote';
  file_hash: string;
  sentence_id: number;
  label?: string | null;
  text?: string | null;
  page?: number | null;
};

export type CanvasTimelineEvent = {
  time: string;
  label: string;
  note?: string | null;
  citation: CanvasCitation;
};

export type CanvasTimelineBlock = {
  type: 'timeline';
  title?: string | null;
  events: CanvasTimelineEvent[];
};

export type ClaimPairRelation = 'agrees' | 'contradicts' | 'extends';

export type CanvasClaimSide = {
  text: string;
  citation: CanvasCitation;
};

export type CanvasClaimPairBlock = {
  type: 'claim_pair';
  relation: ClaimPairRelation;
  left: CanvasClaimSide;
  right: CanvasClaimSide;
};

export type CanvasBlock =
  | CanvasStatBlock
  | CanvasTableBlock
  | CanvasCalloutBlock
  | CanvasMarkdownBlock
  | CanvasSourcesBlock
  | CanvasDagBlock
  | CanvasQuoteBlock
  | CanvasTimelineBlock
  | CanvasClaimPairBlock;

export type CanvasSection = {
  title: string;
  blocks: CanvasBlock[];
};

export type CanvasSpec = {
  schema_version: 1;
  title: string;
  summary?: string | null;
  sections: CanvasSection[];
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
  spec: CanvasSpec | CanvasSpecV2 | null;
  canvas_error?: { code: string; message: string } | null;
  supersedes_id?: string | null;
  created_at: string;
  current: boolean;
};

export function isCanvasSpecV2(spec: CanvasSpec | CanvasSpecV2 | null | undefined): spec is CanvasSpecV2 {
  return Boolean(spec && (spec as CanvasSpecV2).schema_version === 2);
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
  citation: CanvasCitation,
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
  const explicitIds = Array.isArray(citation.sentence_ids)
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

export const tableCellText = (cell: CanvasTableCell): string => (
  typeof cell === 'string' ? cell : cell.text
);

export const tableCellTone = (cell: CanvasTableCell): EvidenceCellTone | null => (
  typeof cell === 'string' ? null : (cell.tone ?? null)
);

export const DAG_NODE_WIDTH = 148;
export const DAG_NODE_HEIGHT = 40;
export const DAG_LAYER_GAP = 56;
export const DAG_ROW_GAP = 20;

export type CanvasDagLayoutNode = {
  id: string;
  label: string;
  x: number;
  y: number;
};

export type CanvasDagLayoutEdge = {
  source: string;
  target: string;
  relation?: DagEdgeRelation | null;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
};

export type CanvasDagLayout = {
  width: number;
  height: number;
  nodes: CanvasDagLayoutNode[];
  edges: CanvasDagLayoutEdge[];
};

export const layoutCanvasDag = (
  nodes: Array<{ id: string; label: string }>,
  edges: Array<{ source: string; target: string; relation?: DagEdgeRelation | null }>,
): CanvasDagLayout => {
  const incoming = new Map(nodes.map((node) => [node.id, 0]));
  const outgoing = new Map(nodes.map((node) => [node.id, [] as string[]]));
  for (const edge of edges) {
    if (!incoming.has(edge.source) || !incoming.has(edge.target)) continue;
    incoming.set(edge.target, (incoming.get(edge.target) || 0) + 1);
    outgoing.get(edge.source)?.push(edge.target);
  }

  const remaining = new Set(nodes.map((node) => node.id));
  const layers: string[][] = [];
  while (remaining.size) {
    const ready = [...remaining].filter((id) => (incoming.get(id) || 0) === 0);
    const layer = ready.length ? ready : [[...remaining][0]];
    layers.push(layer);
    for (const id of layer) {
      remaining.delete(id);
      for (const next of outgoing.get(id) || []) {
        if (remaining.has(next)) incoming.set(next, Math.max(0, (incoming.get(next) || 0) - 1));
      }
    }
  }

  const byId = new Map(nodes.map((node) => [node.id, node]));
  const placed: CanvasDagLayoutNode[] = [];
  const positions = new Map<string, { x: number; y: number }>();
  layers.forEach((layer, column) => {
    layer.forEach((id, row) => {
      const node = byId.get(id);
      if (!node) return;
      const x = column * (DAG_NODE_WIDTH + DAG_LAYER_GAP);
      const y = row * (DAG_NODE_HEIGHT + DAG_ROW_GAP);
      placed.push({ id, label: node.label, x, y });
      positions.set(id, { x, y });
    });
  });

  const laidEdges: CanvasDagLayoutEdge[] = edges.flatMap((edge) => {
    const from = positions.get(edge.source);
    const to = positions.get(edge.target);
    if (!from || !to) return [];
    return [{
      source: edge.source,
      target: edge.target,
      relation: edge.relation ?? null,
      x1: from.x + DAG_NODE_WIDTH,
      y1: from.y + DAG_NODE_HEIGHT / 2,
      x2: to.x,
      y2: to.y + DAG_NODE_HEIGHT / 2,
    }];
  });

  return {
    width: Math.max(DAG_NODE_WIDTH, layers.length * DAG_NODE_WIDTH + Math.max(0, layers.length - 1) * DAG_LAYER_GAP),
    height: Math.max(
      DAG_NODE_HEIGHT,
      Math.max(0, ...layers.map((layer) => layer.length)) * DAG_NODE_HEIGHT
        + Math.max(0, Math.max(0, ...layers.map((layer) => layer.length)) - 1) * DAG_ROW_GAP,
    ),
    nodes: placed,
    edges: laidEdges,
  };
};

export const canvasSpecCounts = (spec: CanvasSpec) => {
  const blocks = spec.sections.flatMap((section) => section.blocks);
  return {
    sections: spec.sections.length,
    stats: blocks.filter((block) => block.type === 'stat').length,
    sources: blocks.reduce((count, block) => {
      if (block.type === 'sources') return count + block.citations.length;
      if (block.type === 'timeline') return count + block.events.length;
      if (block.type === 'claim_pair') return count + 2;
      if (block.type === 'quote') return count + 1;
      return count;
    }, 0),
  };
};
