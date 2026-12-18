import { renderMermaidSvg } from './mermaid-render.mjs';

function escapeJsTemplate(s) {
  return String(s)
    .replace(/\\/g, '\\\\')
    .replace(/`/g, '\\`')
    .replace(/\$\{/g, '\\${');
}

function mermaidFigureJsx({ ok, svg, error }, { tsx }) {
  if (ok && svg) {
    if (tsx) {
      return `<MermaidFigure svg={\`${escapeJsTemplate(svg)}\`} />`;
    }
    return `<MermaidFigure svg={\`${escapeJsTemplate(svg)}\`} />`;
  }
  const msg = error || 'Invalid Mermaid diagram';
  return `<MermaidFigure error={${JSON.stringify(msg)}} />`;
}

async function replaceMermaidFences(text, { tsx }) {
  const re = /```mermaid\s*\n([\s\S]*?)```/gi;
  let out = '';
  let last = 0;
  let match;
  while ((match = re.exec(text))) {
    out += text.slice(last, match.index);
    const rendered = await renderMermaidSvg(match[1]);
    out += `${mermaidFigureJsx(rendered, { tsx })}\n\n`;
    last = match.index + match[0].length;
  }
  out += text.slice(last);
  return out;
}

async function replaceMermaidComponents(text) {
  const patterns = [
    /<Mermaid\s+chart=\{`([\s\S]*?)`\}\s*\/>/g,
    /<Mermaid\s+chart="([^"]*)"\s*\/>/g,
    /<Mermaid\s+chart='([^']*)'\s*\/>/g,
  ];
  let out = text;
  for (const re of patterns) {
    const parts = [];
    let last = 0;
    let m;
    const src = out;
    out = '';
    while ((m = re.exec(src))) {
      out += src.slice(last, m.index);
      const rendered = await renderMermaidSvg(m[1]);
      out += mermaidFigureJsx(rendered, { tsx: true });
      last = m.index + m[0].length;
    }
    out += src.slice(last);
  }
  return out;
}

export async function transformCanvasSource(format, source) {
  const fmt = String(format || '').toLowerCase();
  let text = String(source || '');
  text = await replaceMermaidFences(text, { tsx: fmt === 'tsx' });
  if (fmt === 'tsx') {
    text = await replaceMermaidComponents(text);
  }
  return text;
}