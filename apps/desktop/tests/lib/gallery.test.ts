import { test } from 'bun:test'
import { gridKeyIntent } from '../../src/lib/gallery/keys.ts'
import { allKeys, clickMode, indexOfKey, keysBetween, NO_SELECTION, pickKey, selectKey } from '../../src/lib/gallery/selection.ts'
import { visibleRows } from '../../src/lib/gallery/window.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function same(actual: unknown, expected: unknown) {
  assert(JSON.stringify(actual) === JSON.stringify(expected), `expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}

const key = (item: string) => item
const list = ['a', 'b', 'c', 'd', 'e']
/** A list loaded a page at a time: 'c' is not there yet. */
const sparse = { length: 5, at: (index: number) => index === 2 ? undefined : list[index] }

test('clickMode: Ctrl or ⌘ toggles, Shift ranges, else single', () => {
  same(clickMode({}), 'single')
  same(clickMode({ ctrlKey: true }), 'toggle')
  same(clickMode({ metaKey: true, shiftKey: true }), 'toggle')
  same(clickMode({ shiftKey: true }), 'range')
})

test('indexOfKey and allKeys skip items not loaded', () => {
  same(indexOfKey(list, key, 'd'), 3)
  same(indexOfKey(list, key, 'x'), -1)
  same(indexOfKey(sparse, key, 'c'), -1)
  same(allKeys(sparse, key), ['a', 'b', 'd', 'e'])
})

test('keysBetween is inclusive, either way round, and null over a gap', () => {
  same(keysBetween(list, key, 'b', 'd'), ['b', 'c', 'd'])
  same(keysBetween(list, key, 'd', 'b'), ['b', 'c', 'd'])
  same(keysBetween(list, key, 'b', 'x'), null)
  same(keysBetween(sparse, key, 'b', 'd'), null)
  same(keysBetween(sparse, key, 'd', 'e'), ['d', 'e'])
})

test('selectKey: single, toggle, range', () => {
  const one = selectKey(NO_SELECTION, 'b', 'single', null)
  same([...one.ids], ['b'])
  same(one.anchor, 'b')
  assert(selectKey(one, 'b', 'single', null) === one, 'a click on the only selected tile changes nothing')
  const two = selectKey(one, 'd', 'toggle', null)
  same([...two.ids], ['b', 'd'])
  same(two.anchor, 'd')
  same([...selectKey(two, 'b', 'toggle', null).ids], ['d'])
  const range = selectKey(one, 'd', 'range', ['b', 'c', 'd'])
  same([...range.ids], ['b', 'c', 'd'])
  same(range.anchor, 'b')
  // no anchor, or an anchor that left the list: the tile alone
  same([...selectKey(NO_SELECTION, 'c', 'range', null).ids], ['c'])
  same(selectKey(one, 'e', 'range', null).anchor, 'e')
})

test('pickKey: toggles off, adds up to max, one pick replaces', () => {
  same(pickKey([], 'a', 1), ['a'])
  same(pickKey(['a'], 'b', 1), ['b'])
  same(pickKey(['a'], 'a', 1), [])
  same(pickKey(['a'], 'b', 3), ['a', 'b'])
  same(pickKey(['a', 'b'], 'c', 2), ['a', 'b'])
  same(pickKey(['a', 'b'], 'a', 2), ['b'])
})

test('gridKeyIntent', () => {
  same(gridKeyIntent('a', true), 'selectAll')
  same(gridKeyIntent('A', true), 'selectAll')
  same(gridKeyIntent('a', false), null)
  same(gridKeyIntent('Escape', false), 'clear')
  same(gridKeyIntent('Delete', false), 'delete')
  same(gridKeyIntent('Backspace', false), 'delete')
  same(gridKeyIntent('Enter', false), 'open')
  same(gridKeyIntent(' ', false), 'toggle')
  for (const move of ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End']) same(gridKeyIntent(move, false), 'move')
  same(gridKeyIntent('x', false), null)
})

test('visibleRows is at least one', () => {
  same(visibleRows(0, 100), 1)
  same(visibleRows(450, 100), 4)
})
