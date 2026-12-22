/** Fixed askPDF research canvas component kit (iframe + validation allowlist). */
import React from 'react';
import { resolveChartKeys } from './chart-keys.mjs';
import { resolveKitTone } from './callout-tone.mjs';
import katex from 'katex';

const CITE_MESSAGE_TYPE = 'askpdf-canvas-cite';
export const OPEN_URL_MESSAGE_TYPE = 'askpdf-canvas-open-url';
const FIGURE_REQUEST_TYPE = 'askpdf-canvas-figure-request';
const FIGURE_RESPONSE_TYPE = 'askpdf-canvas-figure-response';
const OPEN_DOCUMENT_MESSAGE_TYPE = 'askpdf-canvas-open-document';

let figureRequestCounter = 0;

function postToHost(type, payload) {
  try {
    window.parent.postMessage({ type, ...payload }, '*');
  } catch {
    /* ignore */
  }
}

function citeCatalog() {
  const root = globalThis.window;
  return root && root.__ASKPDF_CITE_CATALOG__ ? root.__ASKPDF_CITE_CATALOG__ : {};
}

function citeDisplayLabel(id, children) {
  if (children != null && String(children).trim() !== '') {
    return children;
  }
  const raw = String(id || '');
  const entry = citeCatalog()[raw] || citeCatalog()[raw.toLowerCase()];
  if (entry && entry.label) return entry.label;
  if (entry && entry.title) return String(entry.title);
  if (entry && entry.file_name) {
    const page = entry.page_start ?? entry.page;
    if (page != null && page !== '') return `${entry.file_name} p. ${page}`;
    return String(entry.file_name);
  }
  if (/^src_[0-9a-f]{8,}/i.test(raw)) return 'Source';
  return raw || 'Source';
}

function postCite(citeId) {
  if (!citeId) return;
  postToHost(CITE_MESSAGE_TYPE, { citeId });
}

export function WebLink({ href, children, className }) {
  const onClick = (e) => {
    e.preventDefault();
    const url = String(href || '').trim();
    if (!/^https?:\/\//i.test(url)) return;
    postToHost(OPEN_URL_MESSAGE_TYPE, { url });
  };
  return (
    <button
      type="button"
      className={className ? `askpdf-weblink ${className}` : 'askpdf-weblink'}
      onClick={onClick}
    >
      {children ?? href}
    </button>
  );
}

export function Cite({ id, children }) {
  const label = citeDisplayLabel(id, children);
  const title = citeCatalog()[String(id || '').toLowerCase()]?.label || label;
  return (
    <button
      type="button"
      className="askpdf-cite"
      data-cite-id={id}
      title={typeof title === 'string' ? title : undefined}
      onClick={() => postCite(id)}
    >
      {label}
    </button>
  );
}

export function Callout({ tone, type, title, children }) {
  const resolved = resolveKitTone({ tone, type, fallback: 'info' });
  return (
    <aside className={`askpdf-callout askpdf-callout-${resolved}`} data-tone={resolved}>
      {title ? <div className="askpdf-callout-title">{title}</div> : null}
      <div className="askpdf-callout-body">{children}</div>
    </aside>
  );
}

const BADGE_TONE_ALIASES = {
  neutral: 'neutral',
  info: 'neutral',
  note: 'neutral',
  success: 'success',
  warning: 'warning',
  warn: 'warning',
  danger: 'danger',
  error: 'danger',
};

function resolveBadgeTone({ tone, type }) {
  const raw = String(tone ?? type ?? 'neutral').trim().toLowerCase();
  return BADGE_TONE_ALIASES[raw] || 'neutral';
}

export function Badge({ tone, type, children }) {
  const resolved = resolveBadgeTone({ tone, type });
  return (
    <span className={`askpdf-badge askpdf-badge-${resolved}`} data-tone={resolved}>
      {children}
    </span>
  );
}

function cellText(value) {
  if (value == null) return '';
  return String(value);
}

function compareValues(a, b) {
  const na = Number(a);
  const nb = Number(b);
  if (!Number.isNaN(na) && !Number.isNaN(nb) && String(a).trim() !== '' && String(b).trim() !== '') {
    return na - nb;
  }
  return cellText(a).localeCompare(cellText(b), undefined, { numeric: true, sensitivity: 'base' });
}

const TABLE_SEARCH_ROW_THRESHOLD = 8;

export function Table({ columns, rows, sortable, searchable }) {
  const [sortCol, setSortCol] = React.useState(null);
  const [sortDir, setSortDir] = React.useState('asc');
  const [query, setQuery] = React.useState('');
  const cols = columns || [];
  const allRows = rows || [];
  const showSearch =
    Boolean(searchable) || (searchable !== false && allRows.length > TABLE_SEARCH_ROW_THRESHOLD);

  const onHeaderClick = (index) => {
    if (!sortable) return;
    if (sortCol === index) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortCol(index);
      setSortDir('asc');
    }
  };

  const filtered = React.useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return allRows;
    return allRows.filter((row) =>
      row.some((cell) => cellText(cell).toLowerCase().includes(q)),
    );
  }, [allRows, query]);

  const sorted = React.useMemo(() => {
    if (!sortable || sortCol == null) return filtered;
    const dir = sortDir === 'desc' ? -1 : 1;
    return [...filtered].sort((ra, rb) => dir * compareValues(ra[sortCol], rb[sortCol]));
  }, [filtered, sortCol, sortDir, sortable]);

  return (
    <div className="askpdf-table-wrap" data-sortable={sortable ? 'true' : 'false'}>
      {showSearch ? (
        <label className="askpdf-table-search">
          <span className="askpdf-sr-only">Filter table</span>
          <input
            type="search"
            placeholder="Filter rows…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
      ) : null}
      <table className="askpdf-table">
        <thead>
          <tr>
            {cols.map((col, index) => {
              const active = sortCol === index;
              const indicator = active ? (sortDir === 'asc' ? ' ▲' : ' ▼') : sortable ? ' ⇅' : '';
              return (
                <th key={`${col}-${index}`} scope="col">
                  {sortable ? (
                    <button
                      type="button"
                      className="askpdf-table-sort"
                      onClick={() => onHeaderClick(index)}
                    >
                      {col}
                      <span aria-hidden="true">{indicator}</span>
                    </button>
                  ) : (
                    col
                  )}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {sorted.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => (
                <td key={j}>{cell}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const CHART_PAD = { top: 16, right: 12, bottom: 36, left: 40 };

function chartRows(data) {
  return Array.isArray(data) ? data : [];
}

function ChartTooltip({ active, x, y, label, value }) {
  if (!active) return null;
  return (
    <g className="askpdf-chart-tooltip" transform={`translate(${x}, ${y})`}>
      <rect x={-4} y={-22} width={globalThis.Math.max(60, label.length * 6 + 24)} height={20} rx={4} />
      <text x={4} y={-8}>
        {label}: {value}
      </text>
    </g>
  );
}

export function BarChart({ data = [], xKey, yKey, title, height = 200 }) {
  const [hover, setHover] = React.useState(null);
  const width = 420;
  const rows = chartRows(data);
  const { xKey: xResolved, yKey: yResolved } = resolveChartKeys(rows, xKey, yKey);
  const innerW = width - CHART_PAD.left - CHART_PAD.right;
  const innerH = height - CHART_PAD.top - CHART_PAD.bottom;
  const values = rows.map((d) => Number(d[yResolved]) || 0);
  const maxY = values.length ? globalThis.Math.max(...values, 1) : 1;
  const step = innerW / globalThis.Math.max(rows.length, 1);
  const barW = globalThis.Math.max(8, step * 0.65);
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => ({ f, v: globalThis.Math.round(maxY * f) }));

  return (
    <figure className="askpdf-chart askpdf-barchart" aria-label={title || 'Bar chart'}>
      {title ? <figcaption>{title}</figcaption> : null}
      <svg viewBox={`0 0 ${width} ${height}`} role="img" className="askpdf-chart-svg">
        <g transform={`translate(${CHART_PAD.left}, ${CHART_PAD.top})`}>
          {yTicks.map(({ f, v }) => {
            const y = innerH - f * innerH;
            return (
              <g key={f}>
                <line x1={0} x2={innerW} y1={y} y2={y} className="askpdf-chart-grid" />
                <text x={-6} y={y + 4} textAnchor="end" className="askpdf-chart-tick">
                  {v}
                </text>
              </g>
            );
          })}
          {rows.map((d, i) => {
            const val = Number(d[yResolved]) || 0;
            const h = (val / maxY) * innerH;
            const x = i * step + (step - barW) / 2;
            const y = innerH - h;
            const label = cellText(d[xResolved]);
            const active = hover === i;
            return (
              <g
                key={i}
                onMouseEnter={() => setHover(i)}
                onMouseLeave={() => setHover(null)}
                onFocus={() => setHover(i)}
                onBlur={() => setHover(null)}
                tabIndex={0}
              >
                <rect x={x} y={y} width={barW} height={h} className="askpdf-chart-bar" rx={3} />
                <text
                  x={x + barW / 2}
                  y={innerH + 16}
                  textAnchor="middle"
                  className="askpdf-chart-tick"
                >
                  {label}
                </text>
                <text x={x + barW / 2} y={y - 4} textAnchor="middle" className="askpdf-chart-value">
                  {val}
                </text>
                {active ? <ChartTooltip active x={x + barW / 2} y={y - 8} label={label} value={val} /> : null}
              </g>
            );
          })}
        </g>
      </svg>
    </figure>
  );
}

export function LineChart({ data = [], xKey, yKey, yKeys, title, height = 200 }) {
  const [hover, setHover] = React.useState(null);
  const width = 420;
  const points = chartRows(data);
  const { xKey: xResolved, yKey: yResolved } = resolveChartKeys(points, xKey, yKey);
  const seriesKeys = yKeys?.length ? yKeys : yKey ? [yKey] : yResolved ? [yResolved] : [];
  const keys = seriesKeys;
  const allY = points.flatMap((d) => keys.map((k) => Number(d[k]) || 0));
  const maxY = globalThis.Math.max(...allY, 1);
  const innerW = width - CHART_PAD.left - CHART_PAD.right;
  const innerH = height - CHART_PAD.top - CHART_PAD.bottom;
  const step = innerW / globalThis.Math.max(points.length - 1, 1);
  const palette = ['#4c6ef5', '#12b886', '#fa5252', '#fab005'];

  const lines = keys.map((key, sIdx) => {
    const coords = points.map((d, i) => {
      const val = Number(d[key]) || 0;
      const x = i * step;
      const y = innerH - (val / maxY) * innerH;
      return { x, y, val, label: cellText(d[xResolved]), key };
    });
    const path = coords.map((c, i) => `${i === 0 ? 'M' : 'L'}${c.x},${c.y}`).join(' ');
    const area = `${path} L${coords[coords.length - 1]?.x ?? 0},${innerH} L0,${innerH} Z`;
    return { key, coords, path, area, color: palette[sIdx % palette.length] };
  });

  return (
    <figure className="askpdf-chart askpdf-linechart" aria-label={title || 'Line chart'}>
      {title ? <figcaption>{title}</figcaption> : null}
      <svg viewBox={`0 0 ${width} ${height}`} role="img" className="askpdf-chart-svg">
        <g transform={`translate(${CHART_PAD.left}, ${CHART_PAD.top})`}>
          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const y = innerH - f * innerH;
            return (
              <line key={f} x1={0} x2={innerW} y1={y} y2={y} className="askpdf-chart-grid" />
            );
          })}
          {lines.map((line) => (
            <g key={line.key}>
              <path d={line.area} fill={line.color} fillOpacity={0.12} stroke="none" />
              <path d={line.path} fill="none" stroke={line.color} strokeWidth={2} />
              {line.coords.map((c, i) => (
                <circle
                  key={i}
                  cx={c.x}
                  cy={c.y}
                  r={hover === i ? 5 : 3}
                  fill={line.color}
                  onMouseEnter={() => setHover(i)}
                  onMouseLeave={() => setHover(null)}
                />
              ))}
            </g>
          ))}
          {points.map((d, i) => (
            <text
              key={i}
              x={i * step}
              y={innerH + 16}
              textAnchor="middle"
              className="askpdf-chart-tick"
            >
              {cellText(d[xResolved])}
            </text>
          ))}
        </g>
      </svg>
    </figure>
  );
}

export function MetricCard({ label, value, delta, tone = 'neutral', detail }) {
  const deltaClass =
    delta == null ? '' : String(delta).trim().startsWith('-') ? 'down' : 'up';
  return (
    <div className={`askpdf-metric-card askpdf-metric-${tone}`}>
      <div className="askpdf-metric-label">{label}</div>
      <div className="askpdf-metric-value">{value}</div>
      {delta != null ? (
        <div className={`askpdf-metric-delta askpdf-metric-delta-${deltaClass}`}>{delta}</div>
      ) : null}
      {detail ? <div className="askpdf-metric-detail">{detail}</div> : null}
    </div>
  );
}

export function MetricGrid({ children }) {
  return <div className="askpdf-metric-grid">{children}</div>;
}

export function Tabs({ children, defaultIndex = 0 }) {
  const items = React.useMemo(
    () =>
      React.Children.toArray(children)
        .filter(Boolean)
        .map((child, index) => ({
          index,
          label: child.props?.label ?? `Tab ${index + 1}`,
          body: child.props?.children,
        })),
    [children],
  );
  const [active, setActive] = React.useState(defaultIndex);

  const onKeyDown = (e, index) => {
    if (e.key === 'ArrowRight') {
      e.preventDefault();
      setActive((index + 1) % items.length);
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setActive((index - 1 + items.length) % items.length);
    }
  };

  return (
    <div className="askpdf-tabs">
      <div role="tablist" aria-label="Sections" className="askpdf-tablist">
        {items.map((item) => (
          <button
            key={item.index}
            type="button"
            role="tab"
            id={`askpdf-tab-${item.index}`}
            aria-selected={active === item.index}
            aria-controls={`askpdf-panel-${item.index}`}
            tabIndex={active === item.index ? 0 : -1}
            className={active === item.index ? 'askpdf-tab-active' : 'askpdf-tab'}
            onClick={() => setActive(item.index)}
            onKeyDown={(e) => onKeyDown(e, item.index)}
          >
            {item.label}
          </button>
        ))}
      </div>
      {items.map((item) => (
        <section
          key={item.index}
          role="tabpanel"
          id={`askpdf-panel-${item.index}`}
          aria-labelledby={`askpdf-tab-${item.index}`}
          hidden={active !== item.index}
          className="askpdf-tabpanel"
        >
          {item.body}
        </section>
      ))}
    </div>
  );
}

export function Tab({ label, children }) {
  return (
    <div data-askpdf-tab={label} className="askpdf-tab-slot">
      {children}
    </div>
  );
}

export function Collapsible({ title, children, defaultOpen }) {
  const [open, setOpen] = React.useState(Boolean(defaultOpen));
  return (
    <details className="askpdf-collapsible" open={open} onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary onClick={(e) => { e.preventDefault(); setOpen(!open); }}>{title}</summary>
      <div className="askpdf-collapsible-body">{children}</div>
    </details>
  );
}

export function ComparisonView({ children }) {
  return <div className="askpdf-comparison">{children}</div>;
}

export function ComparisonColumn({ title, children }) {
  return (
    <div className="askpdf-comparison-col">
      <h3>{title}</h3>
      {children}
    </div>
  );
}

export function ResearchCanvas({ children }) {
  return <article className="askpdf-research-canvas">{children}</article>;
}

/** Compile-time placeholder; source is rewritten to MermaidFigure before boot compile. */
export function Mermaid({ chart, children }) {
  const fallback = chart ?? children;
  return (
    <div className="askpdf-mermaid-pending" role="status">
      Mermaid diagram pending compile: {String(fallback || '').slice(0, 40)}
    </div>
  );
}

export function MermaidFigure({ svg, error }) {
  if (error) {
    return (
      <figure className="askpdf-mermaid askpdf-mermaid-error" role="alert">
        <figcaption>Diagram could not be rendered</figcaption>
        <pre>{error}</pre>
      </figure>
    );
  }
  if (!svg) return null;
  return (
    <figure
      className="askpdf-mermaid"
      aria-label="Diagram"
      dangerouslySetInnerHTML={{ __html: svg }}
    />
  );
}

function normalizePdfFigureProps(props) {
  const p = props || {};
  const documentId = String(p.documentId || p.doc || '').trim();
  const assetId = String(p.assetId || p.id || '').trim();
  const page = p.page != null && p.page !== '' ? Number(p.page) : null;
  const region = p.region != null && String(p.region).trim() !== '' ? String(p.region).trim() : null;
  return { documentId, assetId, page, region, caption: p.caption, alt: p.alt };
}

export function PdfFigure(props) {
  const { documentId, assetId, page, region, caption, alt } = normalizePdfFigureProps(props);
  const [dataUrl, setDataUrl] = React.useState('');
  const [resolvedPage, setResolvedPage] = React.useState(
    Number.isFinite(page) && page > 0 ? Number(page) : null,
  );
  const [error, setError] = React.useState('');
  const [loading, setLoading] = React.useState(true);
  const [expanded, setExpanded] = React.useState(false);
  const requestIdRef = React.useRef('');

  React.useEffect(() => {
    if (!documentId) {
      setError('Missing document id');
      setLoading(false);
      return undefined;
    }
    const requestId = `fig-${++figureRequestCounter}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
    requestIdRef.current = requestId;
    setLoading(true);
    setError('');
    setDataUrl('');
    setResolvedPage(Number.isFinite(page) && page > 0 ? Number(page) : null);
    const onMessage = (event) => {
      const data = event.data;
      if (!data || data.type !== FIGURE_RESPONSE_TYPE || data.requestId !== requestId) return;
      if (data.error) {
        setError(String(data.error));
        setLoading(false);
        return;
      }
      if (typeof data.dataUrl === 'string' && data.dataUrl.startsWith('data:image/png')) {
        setDataUrl(data.dataUrl);
        if (data.page != null && Number(data.page) > 0) {
          setResolvedPage(Number(data.page));
        }
        setLoading(false);
      } else {
        setError('Invalid figure response');
        setLoading(false);
      }
    };
    window.addEventListener('message', onMessage);
    postToHost(FIGURE_REQUEST_TYPE, {
      requestId,
      documentId,
      assetId: assetId || undefined,
      page: Number.isFinite(page) && page > 0 ? page : undefined,
      region: region || undefined,
    });
    return () => window.removeEventListener('message', onMessage);
  }, [documentId, assetId, page, region]);

  React.useEffect(() => {
    if (!expanded) return undefined;
    const onKey = (event) => {
      if (event.key === 'Escape') setExpanded(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [expanded]);

  const label = (alt != null && String(alt).trim() !== '')
    ? String(alt).trim()
    : (caption != null && String(caption).trim() !== '' ? String(caption).trim() : 'PDF figure');

  const openDocument = () => {
    if (!documentId) return;
    postToHost(OPEN_DOCUMENT_MESSAGE_TYPE, {
      documentId,
      page: resolvedPage,
    });
  };

  return (
    <figure className="askpdf-pdf-figure">
      {loading && !dataUrl ? <div className="askpdf-pdf-figure-skeleton" aria-hidden /> : null}
      {dataUrl ? (
        <img
          className="askpdf-pdf-figure-img"
          src={dataUrl}
          alt={label}
          onClick={() => setExpanded(true)}
          style={{ cursor: 'zoom-in' }}
        />
      ) : null}
      {error ? <p className="askpdf-pdf-figure-error" role="alert">{error}</p> : null}
      {caption ? <figcaption className="askpdf-pdf-figure-caption">{caption}</figcaption> : null}
      <div className="askpdf-pdf-figure-actions">
        {dataUrl ? (
          <button type="button" onClick={() => setExpanded((value) => !value)}>
            {expanded ? 'Close zoom' : 'Zoom'}
          </button>
        ) : null}
        {resolvedPage ? (
          <button type="button" onClick={openDocument}>{`View in PDF (p. ${resolvedPage})`}</button>
        ) : (
          <button type="button" onClick={openDocument}>Open in PDF</button>
        )}
      </div>
      {expanded && dataUrl ? (
        <div
          className="askpdf-pdf-figure-lightbox"
          role="dialog"
          aria-modal="true"
          aria-label="Expanded figure"
          onClick={() => setExpanded(false)}
        >
          <button type="button" className="askpdf-pdf-figure-lightbox-close" onClick={() => setExpanded(false)}>
            Close
          </button>
          <img src={dataUrl} alt={label} onClick={(event) => event.stopPropagation()} />
        </div>
      ) : null}
    </figure>
  );
}

export function MathBlock({ children, display }) {
  const text = String(children || '').trim();
  if (!text) return null;
  let html = text;
  try {
    html = katex.renderToString(text, {
      throwOnError: false,
      displayMode: Boolean(display),
      output: 'mathml',
      strict: 'ignore',
    });
  } catch {
    html = text;
  }
  const className = display ? 'askpdf-math askpdf-math-display' : 'askpdf-math askpdf-math-inline';
  const Tag = display ? 'div' : 'span';
  return <Tag className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}

export const ASKPDF_CANVAS_KIT = {
  Cite,
  Callout,
  Table,
  BarChart,
  LineChart,
  MetricCard,
  MetricGrid,
  Badge,
  Tabs,
  Tab,
  Collapsible,
  ComparisonView,
  ComparisonColumn,
  ResearchCanvas,
  Mermaid,
  MermaidFigure,
  MathBlock,
  Math: MathBlock,
  WebLink,
  PdfFigure,
  a: WebLink,
};