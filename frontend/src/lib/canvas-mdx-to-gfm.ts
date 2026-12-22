import type { CanvasCitationV2, CanvasSpecV2 } from './canvas-spec';

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function parseJsxStringAttr(attrs: string, name: string): string | null {
  const re = new RegExp(
    `${escapeRegExp(name)}=(?:\\{([^}]+)\\}|"([^"]*)"|'([^']*)')`,
    'i',
  );
  const match = attrs.match(re);
  if (!match) return null;
  const raw = (match[1] ?? match[2] ?? match[3] ?? '').trim();
  if (match[1]) {
    return raw.replace(/^['"]|['"]$/g, '');
  }
  return raw;
}

function parseJsxArrayLiteral(text: string): unknown[] | null {
  const trimmed = text.trim();
  if (!trimmed.startsWith('[')) return null;
  try {
    // Authoring uses single-quoted JS arrays; JSON.parse needs double quotes.
    const jsonish = trimmed.replace(/'/g, '"').replace(/,\s*]/g, ']');
    const parsed = JSON.parse(jsonish) as unknown;
    return Array.isArray(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function citationLookup(
  id: string,
  citations: CanvasCitationV2[] | undefined,
): CanvasCitationV2 | undefined {
  if (!citations?.length) return undefined;
  const key = String(id || '').trim();
  return citations.find(
    (row) => row.cite_id === key || row.cite_id.toLowerCase() === key.toLowerCase(),
  );
}

function formatCitationMarkdown(id: string, citations: CanvasCitationV2[] | undefined): string {
  const entry = citationLookup(id, citations);
  const label = entry?.label?.trim() || 'Source';
  const url = entry?.url?.trim();
  if (url && /^https?:\/\//i.test(url)) {
    return `[${label}](${url})`;
  }
  return `**[${label}]**`;
}

function blockquoteFromLines(lines: string[]): string {
  return lines
    .map((line) => (line.trim() === '' ? '>' : `> ${line}`))
    .join('\n');
}

function replaceBalancedTags(
  source: string,
  tagName: string,
  transform: (attrs: string, inner: string) => string,
): string {
  const openRe = new RegExp(`<${tagName}\\b([^>]*)>`, 'gi');
  let result = '';
  let cursor = 0;
  let match: RegExpExecArray | null;
  while ((match = openRe.exec(source))) {
    const openStart = match.index;
    const openEnd = openRe.lastIndex;
    const closeToken = `</${tagName}>`;
    const closeIdx = source.indexOf(closeToken, openEnd);
    if (closeIdx === -1) break;
    result += source.slice(cursor, openStart);
    const inner = source.slice(openEnd, closeIdx);
    result += transform(match[1] || '', inner.trim());
    cursor = closeIdx + closeToken.length;
    openRe.lastIndex = cursor;
  }
  result += source.slice(cursor);
  return result;
}

function replaceSelfClosing(
  source: string,
  tagName: string,
  transform: (attrs: string) => string,
): string {
  const re = new RegExp(`<${tagName}\\b([^>]*?)\\s*/>`, 'gi');
  return source.replace(re, (_, attrs) => transform(attrs || ''));
}

function replaceOpenCloseSelf(
  source: string,
  tagName: string,
  transform: (attrs: string, inner: string) => string,
): string {
  const re = new RegExp(`<${tagName}\\b([^>]*)>([\\s\\S]*?)<\\/${tagName}>`, 'gi');
  return source.replace(re, (_, attrs, inner) => transform(attrs || '', String(inner).trim()));
}

function tableMarkdownFromAttrs(attrs: string): string {
  const columnsRaw = attrs.match(/columns=\{([\s\S]*?)\}/i)?.[1];
  const rowsRaw = attrs.match(/rows=\{([\s\S]*?)\}/i)?.[1];
  const columns = columnsRaw ? parseJsxArrayLiteral(columnsRaw) : null;
  const rows = rowsRaw ? parseJsxArrayLiteral(rowsRaw) : null;
  if (!columns?.length) return '';
  const header = `| ${columns.map(String).join(' | ')} |`;
  const sep = `| ${columns.map(() => '---').join(' | ')} |`;
  const body = (rows || [])
    .map((row) => {
      if (!Array.isArray(row)) return '';
      const cells = row.map((cell) => String(cell ?? '').replace(/\|/g, '\\|'));
      return `| ${cells.join(' | ')} |`;
    })
    .filter(Boolean)
    .join('\n');
  return [header, sep, body].filter(Boolean).join('\n');
}

function metricCardMarkdown(attrs: string): string {
  const label = parseJsxStringAttr(attrs, 'label') || 'Metric';
  const value = parseJsxStringAttr(attrs, 'value') || '—';
  const delta = parseJsxStringAttr(attrs, 'delta');
  const detail = parseJsxStringAttr(attrs, 'detail');
  const parts = [`**${label}:** ${value}`];
  if (delta) parts.push(`(${delta})`);
  if (detail) parts.push(`— ${detail}`);
  return parts.join(' ');
}

function pdfFigureMarkdown(attrs: string): string {
  const caption = parseJsxStringAttr(attrs, 'caption');
  const alt = parseJsxStringAttr(attrs, 'alt');
  const page = parseJsxStringAttr(attrs, 'page');
  const assetId = parseJsxStringAttr(attrs, 'assetId');
  const label = caption || alt || 'PDF figure';
  const meta = [assetId ? `asset ${assetId}` : null, page ? `page ${page}` : null]
    .filter(Boolean)
    .join(', ');
  return meta ? `*${label}* (${meta})` : `*${label}*`;
}

export function transformCanvasMdxToGfm(
  source: string,
  citations?: CanvasCitationV2[],
): string {
  let text = String(source || '');

  text = replaceBalancedTags(text, 'Callout', (attrs, inner) => {
    const title = parseJsxStringAttr(attrs, 'title');
    const lines: string[] = [];
    if (title) lines.push(`**${title}**`, '');
    if (inner) lines.push(...inner.split('\n'));
    return `${blockquoteFromLines(lines)}\n`;
  });

  text = replaceOpenCloseSelf(text, 'Collapsible', (attrs, inner) => {
    const title = parseJsxStringAttr(attrs, 'title') || 'Details';
    return `### ${title}\n\n${inner}\n`;
  });

  text = replaceBalancedTags(text, 'Tabs', (_, inner) => inner);

  text = replaceOpenCloseSelf(text, 'Tab', (attrs, inner) => {
    const label = parseJsxStringAttr(attrs, 'label') || 'Tab';
    return `#### ${label}\n\n${inner}\n`;
  });

  text = replaceBalancedTags(text, 'ComparisonView', (_, inner) => inner);
  text = replaceOpenCloseSelf(text, 'ComparisonColumn', (attrs, inner) => {
    const title = parseJsxStringAttr(attrs, 'title') || 'Column';
    return `##### ${title}\n\n${inner}\n`;
  });

  text = replaceBalancedTags(text, 'MetricGrid', (_, inner) => `${inner}\n`);

  text = replaceSelfClosing(text, 'MetricCard', (attrs) => `${metricCardMarkdown(attrs)}\n`);
  text = replaceOpenCloseSelf(text, 'MetricCard', (attrs) => metricCardMarkdown(attrs));

  text = replaceSelfClosing(text, 'Table', (attrs) => tableMarkdownFromAttrs(attrs));

  text = replaceSelfClosing(text, 'PdfFigure', (attrs) => `${pdfFigureMarkdown(attrs)}\n`);

  text = replaceSelfClosing(text, 'Cite', (attrs) => {
    const id = parseJsxStringAttr(attrs, 'id') || '';
    return formatCitationMarkdown(id, citations);
  });

  text = replaceOpenCloseSelf(text, 'Cite', (attrs) => {
    const id = parseJsxStringAttr(attrs, 'id') || '';
    return formatCitationMarkdown(id, citations);
  });

  text = replaceOpenCloseSelf(text, 'WebLink', (attrs, inner) => {
    const href = parseJsxStringAttr(attrs, 'href') || '';
    const label = inner.trim() || href;
    return href ? `[${label}](${href})` : label;
  });

  text = replaceOpenCloseSelf(text, 'Badge', (_, inner) => `\`${inner.trim()}\``);

  text = replaceSelfClosing(text, 'Badge', (attrs) => {
    const label = parseJsxStringAttr(attrs, 'children') || '';
    return label ? `\`${label}\`` : '';
  });

  text = replaceOpenCloseSelf(text, 'BarChart', (attrs) => {
    const title = parseJsxStringAttr(attrs, 'title') || 'Bar chart';
    return `*${title} (bar chart)*\n`;
  });

  text = replaceOpenCloseSelf(text, 'LineChart', (attrs) => {
    const title = parseJsxStringAttr(attrs, 'title') || 'Line chart';
    return `*${title} (line chart)*\n`;
  });

  text = replaceOpenCloseSelf(text, 'MermaidFigure', () => '');

  text = replaceOpenCloseSelf(text, 'Mermaid', (attrs, inner) => {
    const chart = parseJsxStringAttr(attrs, 'chart') || inner;
    return chart ? `\`\`\`mermaid\n${chart.trim()}\n\`\`\`\n` : '';
  });

  return text.replace(/\n{3,}/g, '\n\n').trimEnd();
}

export function buildCanvasMarkdownExport(spec: CanvasSpecV2): string {
  const title = spec.title?.trim() || 'Research canvas';
  const rawBody = String(spec.source || '').trim();
  const body = rawBody
    ? transformCanvasMdxToGfm(rawBody, spec.citations)
    : '';
  if (!body) {
    return `# ${title}\n`;
  }
  if (/^#\s/m.test(body)) {
    return body.endsWith('\n') ? body : `${body}\n`;
  }
  return `# ${title}\n\n${body}\n`;
}