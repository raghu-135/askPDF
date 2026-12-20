import * as esbuild from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const outPublic = path.join(repoRoot, 'frontend/public/canvas-sandbox');
fs.mkdirSync(outPublic, { recursive: true });

const styles = fs.readFileSync(path.join(__dirname, 'frame-styles.css'), 'utf8');

await esbuild.build({
  entryPoints: [path.join(__dirname, 'iframe-entry.jsx')],
  alias: {
    '@askpdf/kit': path.join(__dirname, 'kit.jsx'),
  },
  bundle: true,
  format: 'iife',
  platform: 'browser',
  target: 'es2020',
  outfile: path.join(outPublic, 'runtime.js'),
  jsx: 'automatic',
  loader: { '.jsx': 'jsx', '.mjs': 'jsx' },
  external: [],
  minify: true,
  define: { 'process.env.NODE_ENV': '"production"' },
});

const storageShim = `(function(){try{var probe=window.localStorage;}catch(e){var bag={};var mem={getItem:function(k){return Object.prototype.hasOwnProperty.call(bag,k)?String(bag[k]):null;},setItem:function(k,v){bag[k]=String(v);},removeItem:function(k){delete bag[k];},clear:function(){bag={};},key:function(i){return Object.keys(bag)[i]||null;}};try{Object.defineProperty(mem,"length",{get:function(){return Object.keys(bag).length;}});Object.defineProperty(window,"localStorage",{get:function(){return mem;},configurable:true});Object.defineProperty(window,"sessionStorage",{get:function(){return mem;},configurable:true});}catch(err){}}})();`;

const shell = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'; base-uri 'none'; form-action 'none'; img-src 'none';" />
<style>${styles}</style>
</head>
<body>
<script>${storageShim}</script>
<div id="root"></div>
<script>__RUNTIME__</script>
</body>
</html>`;

const runtime = fs.readFileSync(path.join(outPublic, 'runtime.js'), 'utf8');
fs.writeFileSync(path.join(outPublic, 'shell.html'), shell.replace('__RUNTIME__', runtime));

console.log('Built canvas sandbox runtime to', outPublic);