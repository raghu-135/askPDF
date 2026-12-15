/** Minimal askPDF canvas kit for the spike (production would ship a fixed bundle). */
import React from 'react';

function postCite(id: string): void {
  const payload = { type: 'askpdf-cite', id, source: 'canvas-spike' };
  window.parent.postMessage(payload, '*');
}

export function Cite({
  id,
  children,
}: {
  id: string;
  children: React.ReactNode;
}): React.ReactElement {
  return (
    <button
      type="button"
      className="cite"
      data-cite-id={id}
      onClick={() => postCite(id)}
    >
      {children}
    </button>
  );
}

export function Stack({
  gap,
  children,
}: {
  gap: number;
  children: React.ReactNode;
}): React.ReactElement {
  return (
    <div className="stack" style={{ display: 'flex', flexDirection: 'column', gap }}>
      {children}
    </div>
  );
}

export function Text({ children }: { children: React.ReactNode }): React.ReactElement {
  return <p className="text">{children}</p>;
}

export function Card({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}): React.ReactElement {
  return (
    <section className="card">
      <h2>{title}</h2>
      {children}
    </section>
  );
}