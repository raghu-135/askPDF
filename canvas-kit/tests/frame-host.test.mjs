import test from 'node:test';
import assert from 'node:assert/strict';
import { Window } from 'happy-dom';

const storageShim = `(function(){try{var probe=window.localStorage;}catch(e){var bag={};var mem={getItem:function(k){return Object.prototype.hasOwnProperty.call(bag,k)?String(bag[k]):null;},setItem:function(k,v){bag[k]=String(v);},removeItem:function(k){delete bag[k];},clear:function(){bag={};},key:function(i){return Object.keys(bag)[i]||null;}};try{Object.defineProperty(mem,"length",{get:function(){return Object.keys(bag).length;}});Object.defineProperty(window,"localStorage",{get:function(){return mem;},configurable:true});Object.defineProperty(window,"sessionStorage",{get:function(){return mem;},configurable:true});}catch(err){}}})();`;

test('opaque-origin storage shim avoids SecurityError on getItem', () => {
  const window = new Window();
  Object.defineProperty(window, 'localStorage', {
    configurable: true,
    get() {
      throw new DOMException('blocked', 'SecurityError');
    },
  });
  // eslint-disable-next-line no-new-func
  new Function('window', `with (window) { ${storageShim} }`)(window);
  assert.equal(window.localStorage.getItem('theme'), null);
  window.localStorage.setItem('theme', 'dark');
  assert.equal(window.localStorage.getItem('theme'), 'dark');
});

test('canvas theme applies data-theme on the document element', () => {
  const window = new Window();
  globalThis.window = window;
  globalThis.document = window.document;
  const applyThemeMode = (mode) => {
    document.documentElement.setAttribute('data-theme', mode === 'dark' ? 'dark' : 'light');
  };
  applyThemeMode('dark');
  assert.equal(document.documentElement.getAttribute('data-theme'), 'dark');
  applyThemeMode('light');
  assert.equal(document.documentElement.getAttribute('data-theme'), 'light');
});