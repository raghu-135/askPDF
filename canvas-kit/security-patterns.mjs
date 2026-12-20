/** Shared canvas source security rules (user-authored MDX/TSX only). */

export const NETWORK_EXEC_PATTERNS = [
  [/\bfetch\s*\(/, 'fetch'],
  [/\bXMLHttpRequest\b/, 'XMLHttpRequest'],
  [/\bWebSocket\b/, 'WebSocket'],
  [/\bEventSource\b/, 'EventSource'],
  [/\bnavigator\.sendBeacon\s*\(/, 'sendBeacon'],
  [/\bimport\s*\(/, 'dynamic import'],
  [/dangerouslySetInnerHTML/, 'dangerouslySetInnerHTML'],
  [/<script[\s>]/i, 'script tag'],
  [/javascript\s*:/i, 'javascript url'],
];

export const REMOTE_RESOURCE_PATTERNS = [
  [/<img\b[^>]*\bsrc\s*=\s*['"]https?:\/\//i, 'remote img src'],
  [/<img\b[^>]*\bsrc\s*=\s*['"]data:/i, 'data img src'],
  [/<iframe\b/i, 'iframe tag'],
  [/<object\b/i, 'object tag'],
  [/<embed\b/i, 'embed tag'],
  [/<link\b[^>]*\bhref\s*=\s*['"]https?:\/\//i, 'remote link href'],
  [/<audio\b[^>]*\bsrc\s*=\s*['"]https?:\/\//i, 'remote audio src'],
  [/<video\b[^>]*\bsrc\s*=\s*['"]https?:\/\//i, 'remote video src'],
  [/<source\b[^>]*\bsrc\s*=\s*['"]https?:\/\//i, 'remote source src'],
  [/url\s*\(\s*['"]?https?:\/\//i, 'remote css url()'],
];

export function findSecurityViolation(text) {
  const body = String(text || '');
  for (const [re, label] of NETWORK_EXEC_PATTERNS) {
    if (re.test(body)) return { code: 'forbidden_pattern', message: `forbidden pattern: ${label}` };
  }
  for (const [re, label] of REMOTE_RESOURCE_PATTERNS) {
    if (re.test(body)) return { code: 'forbidden_pattern', message: `forbidden pattern: ${label}` };
  }
  return null;
}