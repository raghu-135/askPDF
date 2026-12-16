export const CITE_ID_RE = /src_[a-z0-9_]+/g;

export function extractCitationIds(text) {
  const set = new Set();
  if (!text) return [];
  let m;
  const patterns = [
    /data-cite-id\s*=\s*["'](src_[^"']+)["']/gi,
    /<Cite\s+id\s*=\s*["'](src_[^"']+)["']/gi,
    /"cite(?:Id)?"\s*:\s*"(src_[^"]+)"/gi,
    /\[(src_[^\]]+)\]/g,
    /\bid\s*=\s*["'](src_[^"']+)["']/gi,
  ];
  for (const re of patterns) {
    while ((m = re.exec(text))) set.add(m[1]);
  }
  return [...set];
}