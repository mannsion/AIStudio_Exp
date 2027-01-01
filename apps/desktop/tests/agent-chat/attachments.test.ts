import { test } from 'bun:test'
import { addAttachmentsUpTo } from '../../src/components/agent-chat/agent-panel.tsx'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const sessionId = crypto.randomUUID()
const uuid = (seed: string) => `${seed.padEnd(8, '0')}-0000-0000-0000-000000000000`
const item = (seed: string, label = seed) => ({ kind: 'scratch-image', sessionId, imageId: uuid(seed), label })

test('attachments stop at max and skip duplicates already attached', () => {
  const current = [item('a')]
  const next = addAttachmentsUpTo(current, [item('a'), item('b'), item('c')], 2)
  assert(next.length === 2, `expected 2, got ${next.length}`)
  assert(next.map((entry) => entry.label).join(',') === 'a,b')
})

test('duplicates within the same batch are also skipped', () => {
  const next = addAttachmentsUpTo([], [item('a'), item('a'), item('b')], 5)
  assert(next.length === 2)
})

test('max 0 attaches nothing', () => {
  assert(addAttachmentsUpTo([], [item('a')], 0).length === 0)
})
