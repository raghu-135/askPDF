/** Map MDX `type` / `tone` props to canvas callout tone tokens. */
const TYPE_ALIASES = {
  info: 'info',
  note: 'note',
  warning: 'warning',
  warn: 'warning',
  danger: 'danger',
  error: 'danger',
  success: 'success',
  tip: 'info',
};

export function resolveKitTone({ tone, type, fallback = 'info' }) {
  const raw = String(tone ?? type ?? fallback).trim().toLowerCase();
  return TYPE_ALIASES[raw] || fallback;
}