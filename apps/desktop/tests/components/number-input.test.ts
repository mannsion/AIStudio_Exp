import { test } from 'bun:test'
import { commitNumber, normalizeNumber, numberText, parseNumber, resolveCommit } from '../../src/lib/number-box.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('parseNumber reads finite numbers only', () => {
  assert(parseNumber('12.5') === 12.5)
  assert(parseNumber(' 3 ') === 3)
  assert(parseNumber('') === null && parseNumber('  ') === null)
  assert(parseNumber('abc') === null && parseNumber('Infinity') === null)
})

test('normalizeNumber clamps to the bounds', () => {
  assert(normalizeNumber(500, { min: 1, max: 64 }) === 64)
  assert(normalizeNumber(-3, { min: 1, max: 64 }) === 1)
  assert(normalizeNumber(7.5, {}) === 7.5)
})

test('normalizeNumber snaps to the nearest multiple, then keeps inside the bounds', () => {
  assert(normalizeNumber(1000, { snap: 64 }) === 1024)
  assert(normalizeNumber(1000, { snap: 64, max: 1000 }) === 960)
  assert(normalizeNumber(10, { snap: 64, min: 20 }) === 64)
  assert(normalizeNumber(0.3, { snap: 0.1 }) === 0.3)
})

test('integer rounds to a whole number', () => {
  assert(normalizeNumber(4.6, { integer: true }) === 5)
  assert(normalizeNumber(4.4, { integer: true, min: 5 }) === 5)
})

test('commitNumber returns null when nothing changes', () => {
  assert(commitNumber('', 5, {}) === null)
  assert(commitNumber('x', 5, {}) === null)
  assert(commitNumber('5', 5, {}) === null)
  assert(commitNumber('99', 5, { max: 5 }) === null)
  assert(commitNumber('6', 5, {}) === 6)
  assert(commitNumber('3', null, {}) === 3)
})

test('numberText shows an empty box for no value', () => {
  assert(numberText(null) === '' && numberText(undefined) === '' && numberText(0) === '0')
})

test('allowEmpty: an empty field commits null, once', () => {
  const rules = { min: 1 }
  const emptied = resolveCommit('', 5, rules, true)
  assert(emptied.commit && emptied.value === null)
  assert(!resolveCommit('', null, rules, true).commit)
  assert(!resolveCommit('  ', 5, rules, false).commit)
  const typed = resolveCommit('9', 5, rules, true)
  assert(typed.commit && typed.value === 9)
})
