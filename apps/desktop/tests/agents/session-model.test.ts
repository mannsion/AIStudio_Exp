import { test } from 'bun:test'
import * as v from 'valibot'
import { createAgentSessionOverridesSchema } from '../../src/lib/agents/override-validation.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }

test('a session keeps its own agent model beside its other overrides; an empty or partial choice is refused', () => {
  const schema = createAgentSessionOverridesSchema(1000)
  const kept = v.parse(schema, { model: { provider: 'custom-local', model: 'local-model' }, tools: { look: false } })
  assert(kept.model?.provider === 'custom-local' && kept.model.model === 'local-model', 'kept')
  assert(v.safeParse(schema, {}).success, 'no model: the Settings › Agents choice')
  assert(!v.safeParse(schema, { model: { provider: 'custom-local', model: '' } }).success, 'empty model')
  assert(!v.safeParse(schema, { model: { provider: 'custom-local' } }).success, 'partial choice')
})
