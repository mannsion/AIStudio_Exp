import { test } from 'bun:test'
import { assertEquals, assertStringIncludes } from '@weightroom/core/test-assert'
import { intersectLicenses, lineageSection } from '../src/lineage.ts'
import { referenceOf } from '../src/references.ts'
import { ownSamplingKeys } from '../src/sampling.ts'
import { validateConfiguration } from '../src/configuration.ts'

test('referenceOf prints a model made in AIStudio as local:<record id>, and it has no sampling table keys', () => {
  const source = { type: 'local', by: 'aistudio-forge', id: '01JABC' } as const
  assertEquals(referenceOf(source), 'local:01JABC')
  assertEquals(ownSamplingKeys(source), [])
})

test('a configuration rule may name the local source', () => {
  assertEquals(validateConfiguration({ rules: [{ kinds: ['lora'], families: [{ is: 'qwen-image-2.1' }], sources: ['civitai', 'local'] }] }), [])
  assertEquals(validateConfiguration({ rules: [{ kinds: ['lora'], families: [{ is: 'qwen-image-2.1' }], sources: ['nowhere'] }] }), ['Unknown source "nowhere".'])
})

test('intersectLicenses: the most restrictive of the parents wins', () => {
  assertEquals(intersectLicenses([]), undefined)
  assertEquals(intersectLicenses([undefined, undefined]), undefined)
  assertEquals(intersectLicenses([{ name: 'A', commercialUse: ['Image'] }]), { name: 'A', commercialUse: ['Image'] })
  assertEquals(
    intersectLicenses([
      { name: 'A', commercialUse: ['Image', 'RentCivit', 'Sell'], derivatives: true, credit: false },
      undefined,
      { name: 'B', commercialUse: ['Image', 'Sell'], derivatives: false, credit: true, differentLicense: true },
    ]),
    { name: 'A + B', commercialUse: ['Image', 'Sell'], derivatives: false, credit: true, differentLicense: true },
  )
  assertEquals(intersectLicenses([{ id: 'x', name: 'Same', derivatives: true }, { id: 'x', name: 'Same', derivatives: true }]), { id: 'x', name: 'Same', derivatives: true })
})

test('lineageSection lists every parent by hash with its strength, and the recipe', () => {
  const text = lineageSection(
    [{ sha256: 'abcdef0123456789'.repeat(4), record: '01J', ref: 'civitai:1@2', name: 'Neon Noir', version: 'v2', strength: 0.8, components: { 'blocks.22.to_v': [3, 7] } }],
    { rank: 8 },
  )
  assertStringIncludes(text, '## Lineage')
  assertStringIncludes(text, '- **Neon Noir (v2)**: strength 0.8, sha256 `abcdef012345`, civitai:1@2, components {"blocks.22.to_v":[3,7]}')
  assertStringIncludes(text, '"rank": 8')
})
