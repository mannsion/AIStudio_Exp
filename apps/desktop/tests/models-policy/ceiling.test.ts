import { test } from 'bun:test'
import { allowedModel, nsfwCeiling } from '../../src/lib/models-policy/policy.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

test('nsfwCeiling is false when no open workspace allows NSFW', () => {
  assert(nsfwCeiling([]) === false, 'no open workspaces: false')
  assert(nsfwCeiling([{ nsfw: false }, { nsfw: false }]) === false)
  assert(nsfwCeiling([{}, {}]) === false, 'an unset nsfw field counts as false')
})

test('nsfwCeiling is true as soon as one open workspace allows NSFW, regardless of the others', () => {
  assert(nsfwCeiling([{ nsfw: false }, { nsfw: true }]) === true)
  assert(nsfwCeiling([{ nsfw: true }, { nsfw: false }, { nsfw: false }]) === true, 'order does not matter')
  assert(nsfwCeiling([{ nsfw: true }]) === true, 'a single open workspace allowing it is enough')
})

test('the ceiling is independent of per-workspace narrowing (allowedModel): a workspace can be under the ceiling but still hide a model', () => {
  const ceiling = nsfwCeiling([{ nsfw: false }, { nsfw: true }])
  assert(ceiling === true, 'the shared Weightroom ceiling is open because one workspace allows it')
  // the workspace that itself disallows NSFW still hides nsfw models for its own policy
  assert(allowedModel(false, { nsfw: true }) === false)
  assert(allowedModel(true, { nsfw: true }) === true)
})
