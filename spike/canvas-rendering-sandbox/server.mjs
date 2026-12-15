import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const publicDir = path.join(__dirname, 'public');

const PARENT_PORT = Number(process.env.SPIKE_PARENT_PORT || 19100);
const CANVAS_PORT = Number(process.env.SPIKE_CANVAS_PORT || 19101);

function contentType(filePath) {
  if (filePath.endsWith('.html')) return 'text/html; charset=utf-8';
  if (filePath.endsWith('.js')) return 'text/javascript; charset=utf-8';
  return 'application/octet-stream';
}

function makeServer(name, rootDir, extraHeaders = {}) {
  return http.createServer((req, res) => {
    const urlPath = decodeURIComponent(new URL(req.url || '/', `http://${name}`).pathname);
    const rel = urlPath === '/' ? '/index.html' : urlPath;
    const filePath = path.join(rootDir, rel);
    if (!filePath.startsWith(rootDir)) {
      res.writeHead(403);
      res.end('forbidden');
      return;
    }
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404);
      res.end('not found');
      return;
    }
    const headers = {
      'Content-Type': contentType(filePath),
      'X-Content-Type-Options': 'nosniff',
      ...extraHeaders,
    };
    res.writeHead(200, headers);
    fs.createReadStream(filePath).pipe(res);
  });
}

export function startServers() {
  const parent = makeServer('parent', publicDir, {
    'Content-Security-Policy':
      "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-src 'self' http://127.0.0.1:19101 blob:; connect-src 'self';",
  });
  const canvasOrigin = makeServer('canvas', publicDir, {
    'Content-Security-Policy': "frame-ancestors http://127.0.0.1:19100;",
  });

  return new Promise((resolve) => {
    parent.listen(PARENT_PORT, '127.0.0.1', () => {
      canvasOrigin.listen(CANVAS_PORT, '127.0.0.1', () => {
        resolve({
          parentUrl: `http://127.0.0.1:${PARENT_PORT}`,
          canvasUrl: `http://127.0.0.1:${CANVAS_PORT}`,
          close: () => {
            parent.close();
            canvasOrigin.close();
          },
        });
      });
    });
  });
}

const isMain =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const servers = await startServers();
  console.log(`Parent  ${servers.parentUrl}`);
  console.log(`Canvas  ${servers.canvasUrl}`);
}