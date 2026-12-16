/** Fixed askPDF research canvas component kit (iframe + validation allowlist). */
import React from 'react';

const CITE_MESSAGE_TYPE = 'askpdf-canvas-cite';

function postCite(citeId) {
  if (!citeId) return;
  window.parent.postMessage({ type: CITE_MESSAGE_TYPE, citeId }, '*');
}

export function Cite({ id, children }) {
  const label = children ?? id;
  return (
    <button type="button" className="askpdf-cite" data-cite-id={id} onClick={() => postCite(id)}>
      {label}
    </button>
  );
}

export function Callout({ tone = 'info', children }) {
  return (
    <aside className={`askpdf-callout askpdf-callout-${tone}`} data-tone={tone}>
      {children}
    </aside>
  );
}

export function Table({ columns, rows, sortable }) {
  return (
    <table className="askpdf-table" data-sortable={sortable ? 'true' : 'false'}>
      <thead>
        <tr>
          {columns.map((col) => (
            <th key={col}>{col}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((row, i) => (
          <tr key={i}>
            {row.map((cell, j) => (
              <td key={j}>{cell}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

export function BarChart({ data, xKey, yKey, title }) {
  const max = Math.max(...data.map((d) => Number(d[yKey]) || 0), 1);
  return (
    <figure className="askpdf-barchart" aria-label={title || 'Bar chart'}>
      {title ? <figcaption>{title}</figcaption> : null}
      <div className="askpdf-barchart-bars" role="img">
        {data.map((d, i) => {
          const h = Math.round((Number(d[yKey]) / max) * 100);
          return (
            <div key={i} className="askpdf-barchart-bar" style={{ height: `${h}%` }} title={`${d[xKey]}: ${d[yKey]}`} />
          );
        })}
      </div>
    </figure>
  );
}

export function Tabs({ children }) {
  return <div className="askpdf-tabs">{children}</div>;
}

export function Tab({ label, children }) {
  return (
    <section className="askpdf-tab" data-label={label}>
      <h3 className="askpdf-tab-label">{label}</h3>
      <div>{children}</div>
    </section>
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

export const ASKPDF_CANVAS_KIT = {
  Cite,
  Callout,
  Table,
  BarChart,
  Tabs,
  Tab,
  Collapsible,
  ComparisonView,
  ComparisonColumn,
  ResearchCanvas,
};