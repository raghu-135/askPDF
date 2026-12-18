const X_ALIASES = ['xKey', 'label', 'name', 'category', 'x'];
const Y_ALIASES = ['yKey', 'value', 'count', 'amount', 'y'];

export function resolveChartKeys(data, xKey, yKey) {
  const rows = Array.isArray(data) ? data : [];
  if (!rows.length) {
    return { xKey: xKey || 'x', yKey: yKey || 'y' };
  }
  const sample = rows[0];
  if (!sample || typeof sample !== 'object') {
    return { xKey: xKey || 'x', yKey: yKey || 'y' };
  }
  const keys = Object.keys(sample);
  const pick = (explicit, aliases) => {
    if (explicit && Object.prototype.hasOwnProperty.call(sample, explicit)) return explicit;
    for (const alias of aliases) {
      if (Object.prototype.hasOwnProperty.call(sample, alias)) return alias;
    }
    return null;
  };
  let resolvedX = pick(xKey, X_ALIASES);
  let resolvedY = pick(yKey, Y_ALIASES);
  if (!resolvedX) {
    resolvedX = keys.find((k) => typeof sample[k] === 'string') || keys[0] || 'x';
  }
  if (!resolvedY) {
    resolvedY =
      keys.find((k) => k !== resolvedX && typeof sample[k] === 'number')
      || keys.find((k) => typeof sample[k] === 'number')
      || resolvedX;
  }
  return { xKey: resolvedX, yKey: resolvedY };
}