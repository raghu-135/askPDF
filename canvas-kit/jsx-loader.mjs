import fs from 'node:fs/promises';
import { transform } from 'sucrase';

export async function load(url, context, next) {
  if (url.endsWith('.jsx')) {
    const source = await fs.readFile(new URL(url), 'utf8');
    const { code } = transform(source, {
      transforms: ['jsx'],
      jsxRuntime: 'automatic',
      production: true,
    });
    return { format: 'module', shortCircuit: true, source: code };
  }
  return next(url);
}