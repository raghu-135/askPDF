/** @param {Element} heading */
export function sectionHeadingTitle(heading) {
  const clone = heading.cloneNode(true);
  clone.querySelectorAll('.askpdf-section-followup').forEach((el) => el.remove());
  return (clone.textContent || '').trim();
}

/** @param {Element} rootEl */
export function serializeCanvasRootPrintHtml(rootEl) {
  const clone = rootEl.cloneNode(true);
  clone.querySelectorAll('.askpdf-section-followup, .askpdf-pdf-figure-actions, .askpdf-pdf-figure-lightbox').forEach((el) => el.remove());
  return clone.innerHTML;
}