import { test } from 'bun:test'
import { checkSize, resolveStacks } from '../../src/plugins/image-edit/server/agent/tools.ts'
import { queueText, stackLine } from '../../src/plugins/image-edit/server/agent/profile.ts'
import type { EditStackSummary } from '../../src/plugins/image-edit/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

function stack(id: string, name: string, origin: EditStackSummary['origin'], extra: Partial<EditStackSummary> = {}): EditStackSummary {
  return { id, name, origin, face: { versionId: `${id}-v`, width: 512, height: 768 }, original: `${id}-o`, versions: 1, improved: 0, queued: 0, failed: 0, createdAt: 0, updatedAt: 0, ...extra }
}

const stacks = [
  stack('a', 'IMG_1', 'file'), stack('b', 'IMG_2', 'file', { versions: 3 }), stack('c', 'Hero', 'library', { failed: 1 }), stack('d', 'Hero', 'split', { queued: 2 }),
]

test('selectors resolve ids, names and words in gallery order', () => {
  assert(resolveStacks(['dropped'], stacks, 10).ids.join() === 'a,b')
  assert(resolveStacks(['all'], stacks, 10).ids.length === 4)
  assert(resolveStacks(['edited', 'a'], stacks, 10).ids.join() === 'a,b')
  assert(resolveStacks(['failed'], stacks, 10).ids.join() === 'c')
  assert(resolveStacks(['img_2'], stacks, 10).ids.join() === 'b')
})

test('selectors cap the batch and say how many were left out', () => {
  const result = resolveStacks(['all'], stacks, 3)
  assert(result.ids.length === 3 && result.capped === 1)
})

test('selectors refuse unknown and ambiguous stacks', () => {
  let message = ''
  try { resolveStacks(['nothing'], stacks, 10) } catch (error) { message = (error as Error).message }
  assert(message.includes('no stack'))
  message = ''
  try { resolveStacks(['Hero'], stacks, 10) } catch (error) { message = (error as Error).message }
  assert(message.includes('2 stacks'))
})

test('sizes are checked and normalized; shapes only suit edits and fills', () => {
  assert(checkSize(' 2048×2048 ', false) === '2048x2048')
  assert(checkSize('2X', false) === '2x' && checkSize('4096', false) === '4096' && checkSize('Same', true) === 'same')
  assert(checkSize('16:9', true) === '16:9')
  for (const bad of ['16:9', 'big', '12.5']) {
    let failed = false
    try { checkSize(bad, false) } catch { failed = true }
    assert(failed, `${bad} should be refused`)
  }
})

test('the State lists stacks and the queue in words', () => {
  assert(stackLine(stacks[3]!) === '- d "Hero" · from split · 512×768 · 1 versions · 2 queued')
  assert(stackLine(stacks[2]!).includes('from gallery') && stackLine(stacks[2]!).endsWith('1 failed'))
  assert(stackLine(stack('e', 'Pic', 'file', { versions: 2, improved: 1 })).includes('2 versions + 1 improved'))
  assert(queueText({ queued: 0, running: [], failed: 0 }) === null)
  assert(queueText({ queued: 41, running: [{ stackId: 'a', versionId: 'v', job: null }], failed: 2 }) === '1 running, 41 waiting, 2 failed')
})
