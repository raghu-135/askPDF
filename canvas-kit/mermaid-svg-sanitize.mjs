/**
 * XML-safe Mermaid SVG sanitization and layout repair for server-side render.
 */

const FORBIDDEN_TAGS = new Set([
  'script',
  'foreignobject',
  'iframe',
  'object',
  'embed',
  'link',
  'meta',
  'base',
  'use',
]);

const ALLOWED_TAGS = new Set([
  'svg',
  'g',
  'path',
  'rect',
  'circle',
  'ellipse',
  'polygon',
  'polyline',
  'line',
  'text',
  'tspan',
  'defs',
  'marker',
  'clippath',
  'mask',
  'style',
  'lineargradient',
  'radialgradient',
  'stop',
  'title',
  'desc',
  'span',
  'filter',
  'feflood',
  'fecolormatrix',
  'feoffset',
  'fegaussianblur',
  'feblend',
  'fecomposite',
]);

const GLOBAL_ATTRS = new Set([
  'id',
  'class',
  'style',
  'transform',
  'opacity',
  'fill',
  'stroke',
  'stroke-width',
  'd',
  'x',
  'y',
  'x1',
  'y1',
  'x2',
  'y2',
  'cx',
  'cy',
  'rx',
  'ry',
  'r',
  'width',
  'height',
  'points',
  'viewbox',
  'xmlns',
  'xmlns:xlink',
  'preserveaspectratio',
  'role',
  'aria-roledescription',
  'marker-start',
  'marker-end',
  'marker-mid',
  'text-anchor',
  'font-family',
  'font-size',
  'font-weight',
  'dy',
  'dx',
  'xml:space',
  'refx',
  'refy',
  'markerunits',
  'markerwidth',
  'markerheight',
  'orient',
  'offset',
  'stop-color',
  'stop-opacity',
  'fill-opacity',
  'stroke-opacity',
  'clip-path',
  'mask',
]);

const UNSAFE_URL_RE = /^\s*javascript:/i;

function tagNameOf(node) {
  return String(node.tagName || '').toLowerCase();
}

function sanitizeAttribute(name, value) {
  const key = String(name || '').toLowerCase();
  if (!key || key.startsWith('on')) return null;
  if (key === 'href' || key === 'xlink:href') {
    const href = String(value || '').trim();
    if (!href || UNSAFE_URL_RE.test(href)) return null;
    return [name, href];
  }
  if (key.startsWith('xmlns') || GLOBAL_ATTRS.has(key)) {
    return [name, String(value ?? '')];
  }
  return null;
}

function parseSvgRoot(svg, windowRef) {
  const doc = new windowRef.DOMParser().parseFromString(svg.trim(), 'image/svg+xml');
  const root = doc.documentElement;
  if (!root || tagNameOf(root) !== 'svg') {
    throw new Error('invalid_mermaid_svg_parse');
  }
  return root;
}

function serializeSvgRoot(root, windowRef) {
  return new windowRef.XMLSerializer().serializeToString(root);
}

export function sanitizeMermaidSvgMarkup(svg, { window: windowRef }) {
  if (!svg || typeof svg !== 'string' || !windowRef) {
    throw new Error('invalid_mermaid_svg_input');
  }
  const trimmed = svg.trim();
  if (!trimmed.startsWith('<svg') || !trimmed.includes('</svg>')) {
    throw new Error('invalid_mermaid_svg_root');
  }

  const root = parseSvgRoot(trimmed, windowRef);

  const walk = (node) => {
    const tag = tagNameOf(node);
    if (FORBIDDEN_TAGS.has(tag)) {
      node.remove();
      return;
    }
    if (!ALLOWED_TAGS.has(tag)) {
      const parent = node.parentNode;
      while (node.firstChild) parent?.insertBefore(node.firstChild, node);
      node.remove();
      return;
    }
    for (const attr of [...node.attributes]) {
      const sanitized = sanitizeAttribute(attr.name, attr.value);
      if (!sanitized) node.removeAttribute(attr.name);
      else if (sanitized[1] !== attr.value) node.setAttribute(sanitized[0], sanitized[1]);
    }
    for (const child of [...node.children]) walk(child);
  };
  walk(root);
  return serializeSvgRoot(root, windowRef);
}

function parseTranslate(transform) {
  const match = /translate\s*\(\s*([-\d.]+)(?:[,\s]+([-\d.]+))?\s*\)/i.exec(String(transform || ''));
  if (!match) return { x: 0, y: 0 };
  return { x: parseFloat(match[1]) || 0, y: parseFloat(match[2] || '0') || 0 };
}

function accumulateBounds(bounds, x, y, width, height) {
  if (!(width > 0) && !(height > 0)) return bounds;
  const minX = x;
  const minY = y;
  const maxX = x + width;
  const maxY = y + height;
  if (!bounds) return { minX, minY, maxX, maxY };
  return {
    minX: Math.min(bounds.minX, minX),
    minY: Math.min(bounds.minY, minY),
    maxX: Math.max(bounds.maxX, maxX),
    maxY: Math.max(bounds.maxY, maxY),
  };
}

export function normalizeMermaidSvgViewBox(svg, { window: windowRef }, padding = 12) {
  let root;
  try {
    root = parseSvgRoot(svg, windowRef);
  } catch {
    return svg;
  }

  let bounds = null;
  for (const group of root.querySelectorAll('g.node, g.cluster, g.edgePath, g.edgeLabel')) {
    const { x: tx, y: ty } = parseTranslate(group.getAttribute('transform'));
    for (const rect of group.querySelectorAll('rect')) {
      const w = parseFloat(rect.getAttribute('width') || '0') || 0;
      const h = parseFloat(rect.getAttribute('height') || '0') || 0;
      const rx = parseFloat(rect.getAttribute('x') || '0') || 0;
      const ry = parseFloat(rect.getAttribute('y') || '0') || 0;
      bounds = accumulateBounds(bounds, tx + rx, ty + ry, w, h);
    }
    for (const path of group.querySelectorAll('path.flowchart-link, path.path')) {
      const box = typeof path.getBBox === 'function' ? path.getBBox() : null;
      if (box && (box.width > 0 || box.height > 0)) {
        bounds = accumulateBounds(bounds, tx + box.x, ty + box.y, box.width, box.height);
      }
    }
  }

  if (!bounds) return serializeSvgRoot(root, windowRef);

  const minX = bounds.minX - padding;
  const minY = bounds.minY - padding;
  const width = bounds.maxX - bounds.minX + padding * 2;
  const height = bounds.maxY - bounds.minY + padding * 2;
  if (width > 32 && height > 32) {
    root.setAttribute('viewBox', `${minX} ${minY} ${width} ${height}`);
    root.removeAttribute('style');
    root.setAttribute('width', '100%');
  }
  return serializeSvgRoot(root, windowRef);
}

export function mermaidSvgHasDrawableContent(svg) {
  if (!svg || typeof svg !== 'string') return false;
  if (!/<svg[\s>]/i.test(svg)) return false;

  const hasLabelText = /<tspan[^>]*>[^<\s][\s\S]*?<\/tspan>/i.test(svg)
    || /<text[^>]*>[^<]*\S[^<]*<\/text>/i.test(svg);
  const hasNodeBox = /<rect[^>]*class="[^"]*label-container[^"]*"[^>]*width="(?!0)(?!1\d\b)([^"]+)"/i.test(svg);
  const hasEdge = /<path[^>]*class="[^"]*(flowchart-link|edge-path)[^"]*"/i.test(svg)
    || /<path[^>]*class="[^"]*path[^"]*"/i.test(svg);

  const viewBox = /viewBox="([^"]+)"/i.exec(svg);
  const parts = viewBox ? viewBox[1].split(/\s+/).map((v) => parseFloat(v)) : [];
  const viewW = parts[2] ?? 0;
  const viewH = parts[3] ?? 0;
  const nonDegenerateView = viewW > 32 && viewH > 32;

  return (hasLabelText || hasNodeBox) && (hasEdge || hasNodeBox) && nonDegenerateView;
}