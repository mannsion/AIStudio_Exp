import { test } from 'bun:test'
import { expectationsOf, expectedPeople, peopleCheck, takeCheck } from '../../src/plugins/video/scripts/domain/check.ts'
import { newEntity } from '../../src/plugins/video/scripts/domain/defaults.ts'
import type { EntityState, StateSnapshot } from '../../src/plugins/video/scripts/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('matching counts and steady light are ok', () => {
  const check = peopleCheck(1, [{ at: 0, people: 1, luminance: 0.5 }, { at: 2, people: 1, luminance: 0.5 }], 7)
  assert(check.ok && check.by === 'rules' && check.at === 7 && !check.problems.length)
})

test('a wrong count reports the first and last offending moment', () => {
  const frames = [0, 1, 2, 3].map((at) => ({ at, people: at === 0 ? 1 : 2, luminance: 0.5 }))
  const check = peopleCheck(1, frames, 1)
  assert(!check.ok && check.problems.join('|') === '2 people at 1.0 s, 1 expected|2 people at 3.0 s, 1 expected', check.problems.join('|'))
})

test('a dark frame after the first second is a problem', () => {
  const check = peopleCheck(1, [{ at: 0, people: 1, luminance: 0.5 }, { at: 0.5, people: 1, luminance: 0.1 }, { at: 3, people: 1, luminance: 0.1 }], 1)
  assert(!check.ok && check.problems.join() === 'the picture goes dark at 3 s', check.problems.join())
})

test('frames with no people count are skipped', () => {
  assert(peopleCheck(1, [{ at: 0, people: null, luminance: 0.5 }, { at: 1, people: 1, luminance: 0.5 }], 1).ok)
})

test('expected people are the characters present and on screen', () => {
  const nextId = (() => { let n = 0; return () => `i${++n}` })()
  const entities = [
    newEntity({ id: 'a', kind: 'character', name: 'A', now: 1, card: 'x' }, nextId),
    newEntity({ id: 'b', kind: 'character', name: 'B', now: 1, card: 'x' }, nextId),
    newEntity({ id: 'c', kind: 'character', name: 'C', now: 1, card: 'x' }, nextId),
    newEntity({ id: 'cup', kind: 'object', name: 'Cup', now: 1, card: 'x' }, nextId),
  ]
  const state = (entity: string, present: boolean, offscreen = false) => ({ entity, present, offscreen }) as unknown as EntityState
  const snapshot: StateSnapshot = { a: state('a', true), b: state('b', true, true), c: state('c', false), cup: state('cup', true) }
  assert(expectedPeople({ entities }, snapshot) === 1)
})


function twoPeople() {
  const nextId = (() => { let n = 0; return () => `i${++n}` })()
  const entities = [
    newEntity({ id: 'a', kind: 'character', name: 'A', now: 1, card: 'x' }, nextId),
    newEntity({ id: 'b', kind: 'character', name: 'B', now: 1, card: 'x' }, nextId),
  ]
  const state = (entity: string, present = true, offscreen = false) => ({ entity, present, offscreen }) as unknown as EntityState
  return { entities, start: { a: state('a'), b: state('b') } as StateSnapshot, one: { a: state('a'), b: state('b', false) } as StateSnapshot, none: { a: state('a', false), b: state('b', false) } as StateSnapshot }
}

test('a wide shot expects everyone it shows', () => {
  const { entities, start } = twoPeople()
  const expected = expectationsOf({ entities }, start, start, 'wide')
  assert(expected.min === 2 && expected.max === 2 && !expected.partial)
  const check = takeCheck(expected, [{ at: 0, people: 1, luminance: 0.5 }], 1)
  assert(!check.ok && check.problems.some((one) => one.includes('2 expected')), check.problems.join('|'))
})

test('a close-up may show only part of one person', () => {
  const { entities, one } = twoPeople()
  const expected = expectationsOf({ entities }, one, one, 'close')
  assert(expected.min === 0 && expected.max === 1 && expected.partial)
  assert(takeCheck(expected, [{ at: 0, people: 0, luminance: 0.5 }, { at: 1, people: 1, luminance: 0.5 }], 1).ok)
})

test('a medium shot expects a single person', () => {
  const { entities, one } = twoPeople()
  const expected = expectationsOf({ entities }, one, one, 'medium')
  assert(expected.min === 1 && expected.max === 1)
})

test('an extra person fails even when the framing may show part of one', () => {
  const { entities, one } = twoPeople()
  const expected = expectationsOf({ entities }, one, one, 'close')
  const check = takeCheck(expected, [{ at: 0, people: 2, luminance: 0.5 }], 1)
  assert(!check.ok && check.problems.includes('a second person is on screen where only one is in the shot'), check.problems.join('|'))
  assert(check.signals?.expected.max === 1 && check.rules?.ok === false)
})

test('a shot with nobody on screen expects nobody', () => {
  const { entities, none } = twoPeople()
  assert(expectationsOf({ entities }, none, none, 'extreme-close').max === 0)
})
