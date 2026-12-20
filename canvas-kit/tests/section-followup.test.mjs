import assert from 'node:assert/strict';
import test from 'node:test';
import { Window } from 'happy-dom';

import { sectionHeadingTitle, serializeCanvasRootPrintHtml } from '../canvas-print.mjs';

test('sectionHeadingTitle excludes follow-up button text', () => {
  const window = new Window();
  globalThis.window = window;
  globalThis.document = window.document;
  document.body.innerHTML = '<h2 id="h">Key Findings</h2>';
  const heading = document.getElementById('h');
  const button = document.createElement('button');
  button.className = 'askpdf-section-followup';
  button.textContent = 'Ask follow-up';
  heading.appendChild(button);
  assert.equal(sectionHeadingTitle(heading), 'Key Findings');
  const titleBeforeButton = sectionHeadingTitle(heading);
  assert.equal(titleBeforeButton, 'Key Findings');
  delete globalThis.window;
  delete globalThis.document;
});

test('follow-up section title is captured before Ask follow-up button is appended', () => {
  const window = new Window();
  globalThis.window = window;
  globalThis.document = window.document;
  document.body.innerHTML = '<h3>Methods</h3>';
  const heading = document.querySelector('h3');
  const sectionTitle = sectionHeadingTitle(heading);
  const button = document.createElement('button');
  button.className = 'askpdf-section-followup';
  button.textContent = 'Ask follow-up';
  heading.appendChild(button);
  assert.equal(sectionTitle, 'Methods');
  assert.equal((heading.textContent || '').trim(), 'MethodsAsk follow-up');
  delete globalThis.window;
  delete globalThis.document;
});

test('serializeCanvasRootPrintHtml omits follow-up buttons', () => {
  const window = new Window();
  globalThis.window = window;
  globalThis.document = window.document;
  document.body.innerHTML = '<div id="root"><h2>Results<button class="askpdf-section-followup">Ask follow-up</button></h2><p>Body</p></div>';
  const root = document.getElementById('root');
  const html = serializeCanvasRootPrintHtml(root);
  assert.doesNotMatch(html, /askpdf-section-followup/);
  assert.match(html, /Results/);
  assert.match(html, /Body/);
  delete globalThis.window;
  delete globalThis.document;
});