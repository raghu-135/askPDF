export const CANVAS_COMPOSER_SEED_EVENT = 'askpdf-canvas-composer-seed';

export type CanvasComposerSeedDetail = {
  text: string;
};

export function dispatchCanvasComposerSeed(text: string): void {
  if (typeof window === 'undefined') return;
  window.dispatchEvent(new CustomEvent<CanvasComposerSeedDetail>(CANVAS_COMPOSER_SEED_EVENT, {
    detail: { text },
  }));
}

export function formatCanvasSectionFollowUpPrompt(sectionTitle: string, excerpt: string): string {
  const title = sectionTitle.trim() || 'this section';
  const snippet = excerpt.trim().replace(/\s+/g, ' ').slice(0, 400);
  const quoted = snippet ? `\n\n> ${snippet}` : '';
  return `Follow up on the canvas section "${title}": ask a clarifying question or dig deeper into the evidence.${quoted}`;
}