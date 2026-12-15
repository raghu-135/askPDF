/** Minimal cite/chart/table helpers for format B (inlined in HTML). */
(function () {
  function postCite(id) {
    window.parent.postMessage({ type: 'askpdf-cite', id, source: 'canvas-html-kit' }, '*');
  }
  window.AskpdfKit = {
    postCite,
    mountCites(root) {
      root.querySelectorAll('[data-cite-id]').forEach((el) => {
        el.addEventListener('click', () => postCite(el.getAttribute('data-cite-id')));
      });
    },
    barChart(canvas, spec) {
      const ctx = canvas.getContext('2d');
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);
      const data = spec.values || [];
      const max = Math.max(...data.map((d) => d.value), 1);
      const barW = w / (data.length * 1.5);
      data.forEach((d, i) => {
        const bh = (d.value / max) * (h - 24);
        const x = i * barW * 1.5 + 12;
        ctx.fillStyle = '#3b82f6';
        ctx.fillRect(x, h - bh - 8, barW, bh);
        ctx.fillStyle = '#334155';
        ctx.font = '11px system-ui';
        ctx.fillText(d.label || '', x, h - 2);
      });
    },
  };
})();