import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { classify } from '../src/classify.ts'
import type { Claim } from '../src/types.ts'

test('classify: single strong claim wins, high confidence, no conflicts', () => {
  const claims: Claim[] = [
    { attr: 'kind', value: 'checkpoint', from: 'path:checkpoints', weight: 0.6 },
    { attr: 'family', value: 'illustrious', from: 'civitai.baseModel', weight: 0.9 },
    { attr: 'format', value: 'safetensors', from: 'header', weight: 1 },
  ]
  const c = classify(claims)
  assertEquals(c.kind, 'checkpoint')
  assertEquals(c.family, 'illustrious')
  assertEquals(c.format, 'safetensors')
  assertEquals(c.conflicts, [])
  assert(c.confidence > 0.7, `expected high confidence, got ${c.confidence}`)
})

test('classify: lineage-consistent family claims are not a conflict — the more specific wins', () => {
  const claims: Claim[] = [
    { attr: 'family', value: 'sdxl', from: 'signature:sdxl-unet', weight: 0.85 }, // generic, strong
    { attr: 'family', value: 'illustrious', from: 'civitai.baseModel', weight: 0.8 }, // specific, slightly weaker
    { attr: 'kind', value: 'checkpoint', from: 'path:checkpoints', weight: 0.6 },
  ]
  const c = classify(claims)
  assertEquals(c.family, 'illustrious') // specific wins despite lower weight
  assertEquals(c.conflicts, [])
})

test('classify: a 3-level lineage chain still resolves to the leaf', () => {
  const claims: Claim[] = [
    { attr: 'family', value: 'sdxl', from: 'path:sdxl', weight: 0.6 },
    { attr: 'family', value: 'illustrious', from: 'path:illustrious', weight: 0.6 },
    { attr: 'family', value: 'noobai', from: 'civitai.baseModel', weight: 0.9 },
  ]
  assertEquals(classify(claims).family, 'noobai')
})

test('classify: real family conflict (siblings, not lineage) is recorded and lowers confidence', () => {
  const claims: Claim[] = [
    { attr: 'kind', value: 'checkpoint', from: 'path:checkpoints', weight: 0.6 },
    { attr: 'family', value: 'sdxl', from: 'path:checkpoints/sdxl', weight: 0.6 },
    { attr: 'family', value: 'flux1-dev', from: 'signature:flux-dit', weight: 0.85 },
  ]
  const c = classify(claims)
  assert(c.conflicts.length > 0, 'expected a recorded conflict')
  assertEquals(c.family, 'flux1-dev') // highest weight still wins as the answer
  const agreeing = classify([
    { attr: 'kind', value: 'checkpoint', from: 'a', weight: 0.6 },
    { attr: 'family', value: 'flux1-dev', from: 'b', weight: 0.85 },
  ])
  assert(c.confidence < agreeing.confidence, 'a real conflict should cost confidence')
})

test('classify: pony vs illustrious (both within sdxl, but siblings of each other) is a real conflict', () => {
  const claims: Claim[] = [
    { attr: 'family', value: 'pony', from: 'path:pony', weight: 0.6 },
    { attr: 'family', value: 'illustrious', from: 'civitai.baseModel', weight: 0.8 },
  ]
  const c = classify(claims)
  assert(c.conflicts.length > 0)
  assertEquals(c.family, 'illustrious')
})

test('classify: overrides are final and bypass conflicts entirely', () => {
  const claims: Claim[] = [
    { attr: 'kind', value: 'checkpoint', from: 'path', weight: 0.6 },
    { attr: 'family', value: 'sdxl', from: 'path', weight: 0.6 },
    { attr: 'family', value: 'flux1-dev', from: 'signature', weight: 0.9 },
  ]
  const c = classify(claims, { overrides: { kind: 'lora', family: 'qwen-image-2.1', variant: 'locon' }, format: 'safetensors' })
  assertEquals(c.kind, 'lora')
  assertEquals(c.family, 'qwen-image-2.1')
  assertEquals(c.variant, 'locon')
  assertEquals(c.conflicts, [])
  assertEquals(c.confidence, 1) // kind/family overridden, format given explicitly — nothing left unresolved
  // claims are still kept for the record, even though overridden
  assertEquals(c.claims.length, 3)
})

test('classify: defaults — kind "other", format from options, no evidence at all', () => {
  const c = classify([])
  assertEquals(c.kind, 'other')
  assertEquals(c.family, null)
  assertEquals(c.format, 'other')

  const withFormat = classify([], { format: 'gguf' })
  assertEquals(withFormat.format, 'gguf')
})

test('classify: variant is only set for lora kind', () => {
  const claims: Claim[] = [
    { attr: 'kind', value: 'lora', from: 'path', weight: 0.6 },
    { attr: 'variant', value: 'locon', from: 'signature:locon', weight: 0.85 },
  ]
  assertEquals(classify(claims).variant, 'locon')

  const notLora: Claim[] = [
    { attr: 'kind', value: 'checkpoint', from: 'path', weight: 0.6 },
    { attr: 'variant', value: 'locon', from: 'signature:locon', weight: 0.85 },
  ]
  assertEquals(classify(notLora).variant, undefined)
})

test('classify: agreement between independent claims raises confidence a little', () => {
  const one = classify([{ attr: 'family', value: 'flux1-dev', from: 'a', weight: 0.6 }])
  const two = classify([
    { attr: 'family', value: 'flux1-dev', from: 'a', weight: 0.6 },
    { attr: 'family', value: 'flux1-dev', from: 'b', weight: 0.6 },
  ])
  assert(two.confidence >= one.confidence)
})

test('classify: size claims are ignored (no resolution, no conflicts, no confidence change)', () => {
  const claims: Claim[] = [
    { attr: 'kind', value: 'checkpoint', from: 'path', weight: 0.6 },
    { attr: 'family', value: 'flux1-dev', from: 'a', weight: 0.6 },
  ]
  const without = classify(claims)
  const withSize = classify([...claims, { attr: 'size', value: '1024x1024', from: 'metadata:modelspec.resolution=1024x1024', weight: 0.6 }])
  assertEquals(withSize.kind, without.kind)
  assertEquals(withSize.family, without.family)
  assertEquals(withSize.confidence, without.confidence)
  assertEquals(withSize.conflicts, [])
})

test('classify: an unrelated card family does not keep a header family from its more specific claims (Qwen3-VL 32B beside H3 files)', () => {
  const claims: Claim[] = [
    { attr: 'kind', value: 'text-encoder', from: 'signature:qwen3-vl-32b-text-encoder', weight: 0.9 },
    { attr: 'family', value: 'qwen3', from: 'signature:qwen-vl-text-encoder', weight: 0.85 },
    { attr: 'family', value: 'qwen3-vl-32b', from: 'signature:qwen3-vl-32b-text-encoder', weight: 0.9 },
    { attr: 'family', value: 'minimax-h3', from: 'hf.base_model:MiniMaxAI/MiniMax-H3', weight: 0.8 }, // the repo card
    { attr: 'family', value: 'qwen3-vl', from: 'path:qwen3vl_32b', weight: 0.3 },
  ]
  const c = classify(claims)
  assertEquals(c.family, 'qwen3-vl-32b')
  assertEquals(c.conflicts.length > 0, true) // the card's disagreement is still recorded
})

test('classify: a conflict resolved to a weaker ancestor still refines to its claimed descendant', () => {
  const claims: Claim[] = [
    { attr: 'family', value: 'sdxl', from: 'signature:sdxl-unet', weight: 0.85 },
    { attr: 'family', value: 'illustrious', from: 'path:illustrious', weight: 0.6 },
    { attr: 'family', value: 'flux1', from: 'civitai.baseModel', weight: 0.5 },
  ]
  assertEquals(classify(claims).family, 'illustrious')
})

test('classify: a curated source family wins over the SDXL base model Civitai files bigASP v2.0 under', () => {
  const claims: Claim[] = [
    { attr: 'kind', value: 'checkpoint', from: 'civitai.type', weight: 0.9 },
    { attr: 'family', value: 'sdxl', from: 'civitai.baseModel', weight: 0.8 },
  ]
  const c = classify(claims, { source: 'civitai:502468' })
  assertEquals(c.family, 'bigasp') // the child of the SDXL claim: lineage-consistent, so the more specific one wins
  assertEquals(c.conflicts, [])
  assert(c.claims.some((claim) => claim.from === 'override:civitai:502468' && claim.value === 'bigasp'), 'the curated claim is kept for the UI')
})

test('classify: bigASP v2.5 is filed under Other (no family claim), so the curated family is the answer', () => {
  const claims: Claim[] = [{ attr: 'kind', value: 'checkpoint', from: 'civitai.type', weight: 0.9 }]
  assertEquals(classify(claims).family, null) // Civitai's `Other` names no family
  assertEquals(classify(claims, { source: 'civitai:1789765' }).family, 'bigasp')
})

test('classify: without a source, or for a source outside the table, nothing is curated', () => {
  const claims: Claim[] = [{ attr: 'family', value: 'sdxl', from: 'civitai.baseModel', weight: 0.8 }]
  assertEquals(classify(claims).family, 'sdxl')
  assertEquals(classify(claims, { source: 'civitai:1' }).family, 'sdxl')
  assertEquals(classify(claims, { source: 'hf:someone/else' }).family, 'sdxl')
  assertEquals(classify(claims, { source: 'civitai:1' }).claims.length, 1)
})

test('classify: a user family override still beats a curated source family', () => {
  const claims: Claim[] = [{ attr: 'family', value: 'sdxl', from: 'civitai.baseModel', weight: 0.8 }]
  assertEquals(classify(claims, { source: 'civitai:502468', overrides: { family: 'pony' } }).family, 'pony')
})

test('classify: a record that already carries its curated claim gets it once, not twice, when it is classified again', () => {
  const stored: Claim[] = [
    { attr: 'family', value: 'sdxl', from: 'civitai.baseModel', weight: 0.8 },
    { attr: 'family', value: 'bigasp', from: 'override:civitai:502468', weight: 0.9 },
  ]
  const c = classify(stored, { source: 'civitai:502468' })
  assertEquals(c.claims.filter((claim) => claim.from === 'override:civitai:502468').length, 1)
  assertEquals(c.family, 'bigasp')
})
