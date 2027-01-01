import { test } from 'bun:test'
import { createDice, parseVariety } from '../../src/server/agents/toolsets/variety.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('variety draws every option of an aspect before repeating one, and only the aspects asked for', () => {
  const variety = parseVariety([['pose', 'a | b | c'], ['light', 'x | y'], ['empty', ' | ']])
  assert([...variety.keys()].join() === 'pose,light', 'aspects without options are left out')
  const roll = createDice(variety, null)
  const poses = [roll(), roll(), roll()].map((picks) => picks.pose)
  assert(new Set(poses).size === 3, poses.join())
  assert(Object.keys(createDice(variety, ['light'])()).join() === 'light')
})
