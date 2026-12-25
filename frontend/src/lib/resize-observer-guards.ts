export type Size2d = { width: number; height: number };

export function resizeDimensionsChanged(
  previous: Size2d,
  next: Size2d,
  epsilon = 0.5,
): boolean {
  return (
    Math.abs(previous.width - next.width) > epsilon
    || Math.abs(previous.height - next.height) > epsilon
  );
}

export function applyResizeDimensionsIfChanged(
  previous: Size2d,
  next: Size2d,
  epsilon = 0.5,
): Size2d {
  return resizeDimensionsChanged(previous, next, epsilon) ? next : previous;
}