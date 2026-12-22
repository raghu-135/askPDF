export const CANVAS_COMPOSER_SEED_EVENT = 'askpdf-canvas-composer-seed';

export type CanvasComposerSeedDetail = {
  text: string;
  canvasId: string;
  sectionTitle: string;
  excerpt: string;
};

export function formatCanvasSectionFollowUpPrompt(
  canvasId: string,
  sectionTitle: string,
  excerpt: string,
): string {
  const id = canvasId.trim();
  const title = sectionTitle.trim() || 'this section';
  const snippet = excerpt.trim().replace(/\s+/g, ' ').slice(0, 400);
  const quoted = snippet ? `\n\n> ${snippet}` : '';
  return `Follow up on research canvas ${id}, section "${title}": ask a clarifying question or dig deeper into the evidence.${quoted}`;
}

export function dispatchCanvasComposerSeed(detail: CanvasComposerSeedDetail): void {
  if (typeof window === 'undefined') return;
  window.dispatchEvent(new CustomEvent<CanvasComposerSeedDetail>(CANVAS_COMPOSER_SEED_EVENT, {
    detail,
  }));
}