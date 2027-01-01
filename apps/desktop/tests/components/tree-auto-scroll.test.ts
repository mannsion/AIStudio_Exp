import { test } from 'bun:test'
import { edgeScrollDelta } from '../../src/components/tree/auto-scroll.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('a drag in the middle of the area does not scroll it', () => {
  assert(edgeScrollDelta(300, 100, 500, 40, 20) === 0)
})

test('a drag near the top scrolls up and near the bottom down, faster the nearer the edge', () => {
  assert(edgeScrollDelta(120, 100, 500, 40, 20) < 0)
  assert(edgeScrollDelta(480, 100, 500, 40, 20) > 0)
  assert(Math.abs(edgeScrollDelta(101, 100, 500, 40, 20)) > Math.abs(edgeScrollDelta(135, 100, 500, 40, 20)))
  assert(edgeScrollDelta(500, 100, 500, 40, 20) === 20)
})

test('outside the area, or in an area too small to have a middle, it is handled', () => {
  assert(edgeScrollDelta(50, 100, 500, 40, 20) === 0)
  assert(edgeScrollDelta(600, 100, 500, 40, 20) === 0)
  assert(edgeScrollDelta(100, 100, 100, 40, 20) === 0)
  assert(edgeScrollDelta(102, 100, 110, 40, 20) < 0 && edgeScrollDelta(108, 100, 110, 40, 20) > 0)
})
