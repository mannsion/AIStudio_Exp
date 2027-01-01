import { test } from 'bun:test'
import { assertEquals } from '@weightroom/core/test-assert'
import { evidenceIsGrounded, groundField, groundFields, quoteIsGrounded } from '../mod.ts'

test('quoteIsGrounded: matches whitespace/case-normalized, inside any corpus entry', () => {
  const corpus = ['The  model   runs at 20 Steps, CFG 1.0, sampler EULER.']
  assertEquals(quoteIsGrounded('20 steps, cfg 1.0', corpus), true)
  assertEquals(quoteIsGrounded('30 steps', corpus), false)
})

test('quoteIsGrounded: an empty quote is never grounded', () => {
  assertEquals(quoteIsGrounded('   ', ['anything']), false)
})

test('evidenceIsGrounded: every quote in the list must be grounded, and at least one must exist', () => {
  const corpus = ['steps: 6', 'cfg: 1']
  assertEquals(evidenceIsGrounded([{ url: 'a', quote: 'steps: 6' }, { url: 'b', quote: 'cfg: 1' }], corpus), true)
  assertEquals(evidenceIsGrounded([{ url: 'a', quote: 'steps: 6' }, { url: 'b', quote: 'cfg: 9' }], corpus), false)
  assertEquals(evidenceIsGrounded([], corpus), false)
})

test('groundField: drops a field whose evidence does not check out, keeps it otherwise', () => {
  const corpus = ['this model uses 6 steps']
  const good = { value: 6, evidence: [{ url: 'u', quote: '6 steps' }] }
  const bad = { value: 30, evidence: [{ url: 'u', quote: '30 steps' }] }
  assertEquals(groundField(good, corpus), good)
  assertEquals(groundField(bad, corpus), undefined)
  assertEquals(groundField(undefined, corpus), undefined)
})

test('groundFields: keeps only the grounded entries of a list, drops the field entirely when none survive', () => {
  const corpus = ['already merged in']
  const fields = [
    { value: 'do not add a turbo LoRA', evidence: [{ url: 'u', quote: 'already merged in' }] },
    { value: 'fabricated warning', evidence: [{ url: 'u', quote: 'nowhere to be found' }] },
  ]
  assertEquals(groundFields(fields, corpus)?.length, 1)
  assertEquals(groundFields([fields[1]], corpus), undefined)
  assertEquals(groundFields(undefined, corpus), undefined)
})
