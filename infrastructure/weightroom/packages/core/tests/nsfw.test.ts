import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { effectiveNsfw, nsfwByTerms, nsfwVerdict } from '../mod.ts'

test('nsfw terms: explicit names and tags are caught, ordinary ones are not', () => {
  assert(nsfwByTerms('PornMaster Qwen Image 2.1 Age Slider', undefined, ['age', 'pornmaster', 'slider', 'tool']))
  assert(!nsfwByTerms('Cinematic Photography', 'v1.0', ['style', 'photography']))
  assert(nsfwByTerms('Ponygirl - pony play gear', undefined, ['bdsm']))
  assert(!nsfwByTerms('Cumulus clouds', undefined, ['sky']), 'cum is a whole word, not a prefix')
  assert(nsfwByTerms('Style', 'Nude v2', []), 'the version name counts')
  assert(nsfwByTerms('色情 LoRA', undefined, []), 'script terms match as substrings')
})

test('effective nsfw: override, then source, then terms', () => {
  const base = { name: 'PornMaster', tags: ['slider'] }
  assertEquals(effectiveNsfw({ ...base, nsfw: false }), true)
  assertEquals(nsfwVerdict({ ...base, nsfw: false }), { nsfw: true, by: 'terms', term: 'porn*' })
  assertEquals(effectiveNsfw({ ...base, nsfw: false, overrides: { nsfw: false } }), false, 'a safe override beats the terms')
  assertEquals(effectiveNsfw({ name: 'Cinematic', nsfw: false, overrides: { nsfw: true } }), true)
  assertEquals(nsfwVerdict({ name: 'Cinematic', nsfw: true }).by, 'source')
  assertEquals(nsfwVerdict({ name: 'Cinematic', nsfw: false }), { nsfw: false, by: 'none' })
})
