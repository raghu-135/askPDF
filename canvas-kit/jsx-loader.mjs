import fs from 'node:fs/promises';
import { transformSync } from 'esbuild';

export async function load(url, context, next) {
  if (url.endsWith('.jsx')) {
    const source = await fs.readFile(new URL(url), 'utf8');
    const { code } = transformSync(source, { loader: 'jsx', format: 'esm', jsx: 'automatic' });
    return { format: 'module', shortCircuit: true, source: code };
  }
  return next(url);
}