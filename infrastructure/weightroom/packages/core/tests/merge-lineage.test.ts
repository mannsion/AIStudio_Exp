import { test } from 'bun:test'
import { assertEquals, assertStringIncludes } from '@weightroom/core/test-assert'
import { mergeLineageSection, mergeMethod, parentCardsSection } from '../src/lineage.ts'

test('mergeMethod reads the recipe\'s method, else its model component\'s', () => {
  assertEquals(mergeMethod(undefined), null)
  assertEquals(mergeMethod({}), null)
  assertEquals(mergeMethod({ method: ' slerp ' }), 'slerp')
  assertEquals(mergeMethod({ model: { method: 'ties' } }), 'ties')
})

test('mergeLineageSection names the method, the parents by role and the recipe', () => {
  const text = mergeLineageSection(
    [
      { sha256: 'a'.repeat(64), name: 'Base', version: 'v1', role: 'base', weight: 1, family: 'krea2' },
      { sha256: 'b'.repeat(64), name: 'Style', role: 'lora', weight: 0.4, detail: 'late blocks' },
    ],
    { method: 'add_difference' },
  )
  assertStringIncludes(text, '## Lineage')
  assertStringIncludes(text, 'Merged in AIStudio (add_difference) from:')
  assertStringIncludes(text, '- **Base (v1)**: base, weight 1, krea2, sha256 `aaaaaaaaaaaa`')
  assertStringIncludes(text, '- **Style**: lora, weight 0.4')
  assertStringIncludes(text, 'took late blocks')
  assertStringIncludes(text, '"method": "add_difference"')
  assertStringIncludes(mergeLineageSection([]), '(no parents recorded)')
})

test('parentCardsSection clips cards and skips parents with nothing to say', () => {
  assertEquals(parentCardsSection([{ name: 'Empty', triggerWords: [] }]), '')
  const text = parentCardsSection([
    { name: 'Long', version: 'v2', triggerWords: ['tr1'], card: 'x'.repeat(5000) },
    { name: 'Empty', triggerWords: [] },
  ])
  assertStringIncludes(text, '## Parent cards')
  assertStringIncludes(text, '### Long (v2)')
  assertStringIncludes(text, 'Trigger words: tr1')
  assertEquals(text.includes('Empty'), false)
  assertEquals(text.length < 1800, true)
})
