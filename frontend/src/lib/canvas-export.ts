import type { CanvasSpecV2 } from './canvas-spec';
import { CANVAS_FRAME_PRINT_STYLES, KATEX_PRINT_STYLES } from './canvas-export-styles.generated.ts';
import { buildCanvasMarkdownExport as buildCanvasMarkdownExportFromMdx } from './canvas-mdx-to-gfm.ts';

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
  return buildCanvasMarkdownExportFromMdx(spec);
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

export const PRINT_CONTENT_SECURITY_POLICY =
  "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:; script-src 'none'";

export const CANVAS_PRINT_FRAME_ID = 'askpdf-canvas-print-frame';

const PRINT_FRAME_SANDBOX = 'allow-modals allow-same-origin';

const PRINT_DOCUMENT_STYLES = `${CANVAS_FRAME_PRINT_STYLES}\n${KATEX_PRINT_STYLES}`;

function stripUnsafeElementAttributes(element: Element): void {
  for (const attr of [...element.attributes]) {
    const name = attr.name.toLowerCase();
    if (name.startsWith('on')) {
      element.removeAttribute(attr.name);
      continue;
    }
    if (
      (name === 'href' || name === 'src' || name === 'xlink:href')
      && /^\s*javascript:/i.test(attr.value)
    ) {
      element.removeAttribute(attr.name);
    }
  }
}

/** Defense-in-depth: strip scripts, event handlers, and UI chrome before host-origin print HTML. */
export function sanitizePrintableHtml(
  bodyHtml: string,
  doc: Document = document,
): string {
  const template = doc.createElement('template');
  template.innerHTML = bodyHtml;
  template.content.querySelectorAll('script').forEach((el) => el.remove());
  template.content.querySelectorAll('.askpdf-section-followup').forEach((el) => el.remove());
  template.content.querySelectorAll('*').forEach(stripUnsafeElementAttributes);
  return template.innerHTML;
}

export function buildPrintSrcdoc(title: string, bodyHtml: string): string {
  const safeTitle = title.trim().replace(/[<>&]/g, '') || 'Research canvas';
  return `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8" />
<meta http-equiv="Content-Security-Policy" content="${PRINT_CONTENT_SECURITY_POLICY}">
<title>${safeTitle}</title>
<style>${PRINT_DOCUMENT_STYLES}</style></head><body>${bodyHtml}</body></html>`;
}

export function openCanvasPrintDocument(title: string, bodyHtml: string): void {
  const sanitized = sanitizePrintableHtml(bodyHtml);
  const srcdoc = buildPrintSrcdoc(title, sanitized);

  document.getElementById(CANVAS_PRINT_FRAME_ID)?.remove();

  const printFrame = document.createElement('iframe');
  printFrame.id = CANVAS_PRINT_FRAME_ID;
  printFrame.setAttribute('sandbox', PRINT_FRAME_SANDBOX);
  printFrame.setAttribute('title', 'Canvas print preview');
  printFrame.style.cssText = 'position:fixed;width:0;height:0;border:0;visibility:hidden;';
  printFrame.srcdoc = srcdoc;

  const cleanup = () => {
    printFrame.remove();
  };

  printFrame.addEventListener('load', () => {
    const printWindow = printFrame.contentWindow;
    if (!printWindow) {
      cleanup();
      return;
    }
    const hostWindow = printFrame.ownerDocument.defaultView;
    const onAfterPrint = () => {
      printWindow.removeEventListener('afterprint', onAfterPrint);
      cleanup();
    };
    printWindow.addEventListener('afterprint', onAfterPrint);
    const fallbackTimer = hostWindow?.setTimeout(cleanup, 60_000);
    if (fallbackTimer != null) {
      printWindow.addEventListener(
        'afterprint',
        () => hostWindow.clearTimeout(fallbackTimer),
        { once: true },
      );
    }
    printWindow.print();
  });

  document.body.appendChild(printFrame);
}

export function exportCanvasPdfFromHtml(title: string, bodyHtml: string): void {
  openCanvasPrintDocument(title, bodyHtml);
}