import type { CanvasSpecV2 } from './canvas-spec';

export function sanitizeCanvasExportFilename(title: string, extension: string): string {
  const base = title
    .trim()
    .replace(/[<>:"/\\|?*\u0000-\u001f]/g, '')
    .replace(/\s+/g, ' ')
    .slice(0, 120) || 'canvas';
  const suffix = extension.startsWith('.') ? extension : `.${extension}`;
  return `${base}${suffix}`;
}

export function buildCanvasMarkdownExport(spec: CanvasSpecV2): string {
  const title = spec.title?.trim() || 'Research canvas';
  const body = String(spec.source || '').trim();
  if (!body) {
    return `# ${title}\n`;
  }
  if (/^#\s/m.test(body)) {
    return body.endsWith('\n') ? body : `${body}\n`;
  }
  return `# ${title}\n\n${body}\n`;
}

export function downloadTextFile(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

export function exportCanvasMarkdown(spec: CanvasSpecV2): void {
  const markdown = buildCanvasMarkdownExport(spec);
  downloadTextFile(
    sanitizeCanvasExportFilename(spec.title, '.md'),
    markdown,
    'text/markdown;charset=utf-8',
  );
}

const PRINT_DOCUMENT_STYLES = `
  body { font-family: system-ui, sans-serif; margin: 24px; color: #111; line-height: 1.5; }
  img, svg { max-width: 100%; height: auto; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border: 1px solid #ccc; padding: 6px 8px; text-align: left; }
  @media print { body { margin: 12mm; } }
`;

export function openCanvasPrintDocument(title: string, bodyHtml: string): void {
  const safeTitle = title.trim() || 'Research canvas';
  const doc = `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8" />
<title>${safeTitle.replace(/[<>&]/g, '')}</title>
<style>${PRINT_DOCUMENT_STYLES}</style></head><body>${bodyHtml}</body></html>`;
  const printWindow = window.open('', '_blank', 'noopener,noreferrer');
  if (!printWindow) {
    throw new Error('Unable to open print window. Allow pop-ups for this site and try again.');
  }
  printWindow.document.open();
  printWindow.document.write(doc);
  printWindow.document.close();
  printWindow.focus();
  printWindow.addEventListener('load', () => {
    printWindow.print();
  });
}

export function exportCanvasPdfFromHtml(title: string, bodyHtml: string): void {
  openCanvasPrintDocument(title, bodyHtml);
}