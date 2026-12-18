import test from 'node:test';
import assert from 'node:assert/strict';
import { resolveChartKeys } from '../chart-keys.mjs';

test('resolveChartKeys infers label/value synonyms', () => {
  const data = [{ label: 'Q1', value: 3 }, { label: 'Q2', value: 5 }];
  assert.deepEqual(resolveChartKeys(data, undefined, undefined), { xKey: 'label', yKey: 'value' });
});

test('resolveChartKeys prefers explicit keys when present', () => {
  const data = [{ label: 'Q1', value: 3, x: 'A', y: 9 }];
  assert.deepEqual(resolveChartKeys(data, 'x', 'y'), { xKey: 'x', yKey: 'y' });
});