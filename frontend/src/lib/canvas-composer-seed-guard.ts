import type { CanvasComposerSeedDetail } from './canvas-composer-bridge';

/** Ignore canvas composer seeds that omit a non-empty canvas id. */
export function shouldAcceptCanvasComposerSeed(detail: CanvasComposerSeedDetail | null | undefined): boolean {
  return Boolean(detail?.canvasId?.trim());
}