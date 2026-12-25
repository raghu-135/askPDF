/** Measurement shims so Mermaid layout under happy-dom gets non-zero node boxes. */

export function installHappyDomSvgLayoutShim(windowRef) {
  const proto = windowRef?.SVGGraphicsElement?.prototype;
  if (!proto || proto.__askpdfMermaidLayoutShim) return;
  const originalGetBBox = proto.getBBox.bind(proto);

  const measureTextElement = (el) => {
    const text = String(el.textContent || '').replace(/\s+/g, ' ').trim();
    if (!text) return { w: 0, h: 0 };
    const fontSize = parseFloat(el.getAttribute('font-size') || '14') || 14;
    const width = Math.max(fontSize * 0.55 * text.length, fontSize * 2);
    const height = fontSize * 1.25;
    return { w: width, h: height };
  };

  proto.getBBox = function getBBox() {
    const tag = String(this.tagName || '').toLowerCase();
    if (tag === 'text' || tag === 'tspan') {
      const { w, h } = measureTextElement(this);
      const x = parseFloat(this.getAttribute('x') || '0') || 0;
      const y = parseFloat(this.getAttribute('y') || '0') || 0;
      return { x, y: y - h, width: w, height: h };
    }
    if (tag === 'rect') {
      return {
        x: parseFloat(this.getAttribute('x') || '0') || 0,
        y: parseFloat(this.getAttribute('y') || '0') || 0,
        width: parseFloat(this.getAttribute('width') || '0') || 0,
        height: parseFloat(this.getAttribute('height') || '0') || 0,
      };
    }
    if (tag === 'g') {
      let minX = Infinity;
      let minY = Infinity;
      let maxX = -Infinity;
      let maxY = -Infinity;
      let seen = false;
      for (const child of this.children || []) {
        if (typeof child.getBBox !== 'function') continue;
        try {
          const box = child.getBBox();
          if (!box || (!(box.width > 0) && !(box.height > 0))) continue;
          seen = true;
          minX = Math.min(minX, box.x);
          minY = Math.min(minY, box.y);
          maxX = Math.max(maxX, box.x + box.width);
          maxY = Math.max(maxY, box.y + box.height);
        } catch {
          // ignore nodes happy-dom cannot measure
        }
      }
      if (seen) {
        return { x: minX, y: minY, width: maxX - minX, height: maxY - minY };
      }
    }
    try {
      return originalGetBBox.call(this);
    } catch {
      return { x: 0, y: 0, width: 0, height: 0 };
    }
  };

  if (windowRef.SVGTextElement?.prototype) {
    windowRef.SVGTextElement.prototype.getComputedTextLength = function getComputedTextLength() {
      return measureTextElement(this).w;
    };
  }

  proto.__askpdfMermaidLayoutShim = true;
}