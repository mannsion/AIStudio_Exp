import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { configuredFamilies, scopeOf, validateConfiguration } from '../src/configuration.ts'

test('validateConfiguration: unknown family/kind/format/source/safeRating ids are named; a valid configuration passes', () => {
  const errors = validateConfiguration({
    rules: [{ kinds: ['not-a-kind'], families: [{ within: 'not-a-family' }], formats: ['not-a-format'], sources: ['github'] }],
    nsfw: { allowed: false, safeRating: 'nope' as never },
  })
  for (const name of ['not-a-kind', 'not-a-family', 'not-a-format', 'github', 'nope']) assert(errors.some((e) => e.includes(name)), `${name}: ${errors.join(' ')}`)
  assert(validateConfiguration({ rules: [{ kinds: [], families: [] }] }).length === 2, 'a rule needs kinds and families')

  assertEquals(validateConfiguration({ families: ['sdxl'] } as never), ['Unknown field "families".'], 'an older flat contract is refused')
  assertEquals(validateConfiguration({}), [])
  assertEquals(validateConfiguration({ rules: [{ kinds: ['lora', 'checkpoint'], families: [{ within: 'illustrious' }], formats: ['safetensors'], sources: ['civitai'] }], nsfw: { allowed: false, safeRating: 'pg13' } }), [])
})

test('scopeOf: no rules scopes nothing', () => {
  const s = scopeOf({})
  assert(!s.scoped && s.nsfwAllowed)
  assert(s.allowsItem({ kind: 'llm', family: 'qwen3', format: 'gguf', nsfw: true }))
  assertEquals([s.civitaiTypes(), s.civitaiBaseModels()], [null, null])
})

test('scopeOf: `within` takes descendants, `is` only the family itself', () => {
  const s = scopeOf({ rules: [{ kinds: ['checkpoint'], families: [{ within: 'illustrious' }] }, { kinds: ['vae'], families: [{ is: 'qwen-image' }] }] })
  assert(s.allowsItem({ kind: 'checkpoint', family: 'illustrious' }) && s.allowsItem({ kind: 'checkpoint', family: 'noobai' }))
  assert(!s.allowsItem({ kind: 'checkpoint', family: 'sdxl' }), 'not the parent')
  assert(s.allowsItem({ kind: 'vae', family: 'qwen-image' }))
  assert(!s.allowsItem({ kind: 'vae', family: 'qwen-image-edit' }), '`is` takes no descendants')
})

test('scopeOf: a family wanted for one kind never opens another kind; formats and sources narrow their rule', () => {
  const s = scopeOf({ rules: [
    { kinds: ['vae'], families: [{ is: 'qwen-image' }] },
    { kinds: ['llm'], families: [{ is: 'qwen3.8-flash-next' }], formats: ['gguf'], sources: ['hf'] },
  ] })
  assert(!s.allowsItem({ kind: 'checkpoint', family: 'qwen-image' }), 'the VAE family shows no checkpoints')
  assert(s.allowsItem({ kind: 'llm', family: 'qwen3.8-flash-next', format: 'gguf', source: 'hf' }))
  assert(!s.allowsItem({ kind: 'llm', family: 'qwen3.8-flash-next', format: 'safetensors', source: 'hf' }))
  assert(!s.allowsItem({ kind: 'llm', family: 'qwen3.8-flash-next', source: 'civitai' }), 'a Hub-only rule takes nothing from Civitai')
  assert(s.allowsItem({ kind: null, family: null }), 'unknown kind and family never count against an item')
  assert(!s.allowsKind('llm', 'civitai') && s.allowsKind('llm', 'hf') && s.allowsFamily('qwen3.8-flash-next'))
})

test('scopeOf: each source gets its own rules\' vocabulary', () => {
  const s = scopeOf({ rules: [
    { kinds: ['lora'], families: [{ within: 'illustrious' }] },
    { kinds: ['llm'], families: [{ is: 'qwen3.8-flash-next' }], sources: ['hf'] },
  ] })
  assert(s.civitaiTypes()!.includes('LORA') && !s.civitaiTypes()!.includes('LLM'), JSON.stringify(s.civitaiTypes()))
  assert(s.civitaiBaseModels()!.includes('Illustrious') && s.civitaiBaseModels()!.includes('NoobAI'), JSON.stringify(s.civitaiBaseModels()))
  assert(!s.civitaiBaseModels()!.some((name) => /^Qwen/.test(name)), 'the Hub-only family adds no Civitai base model')
  assertEquals(configuredFamilies(s.configuration).sort(), ['illustrious', 'qwen3.8-flash-next'])
})

test('scopeOf: NSFW is a separate ceiling', () => {
  const s = scopeOf({ rules: [{ kinds: ['checkpoint'], families: [{ within: 'illustrious' }] }], nsfw: { allowed: false } })
  assert(!s.nsfwAllowed && s.allowsItem({ kind: 'checkpoint', family: 'illustrious' }) && !s.allowsItem({ kind: 'checkpoint', family: 'illustrious', nsfw: true }))
})

test('validateConfiguration: uses are checked (by, pinned, sha256 or link, at most 20000)', () => {
  const sha = 'a'.repeat(64)
  const link = { view: 'comfyui' as const, folder: 'loras', name: 'x/y.safetensors' }
  assertEquals(validateConfiguration({ uses: [{ by: 'AIStudio · image stage', pinned: true, sha256: sha }, { by: 'AIStudio', pinned: false, link }] }), [])
  const bad = validateConfiguration({
    uses: [
      { by: '', pinned: true, sha256: sha },
      { by: 'x'.repeat(201), pinned: true, sha256: sha },
      { by: 'ok', pinned: 'yes' as never, sha256: sha },
      { by: 'ok', pinned: true },
      { by: 'ok', pinned: true, sha256: 'ABC' },
      { by: 'ok', pinned: true, link: { view: 'comfyui', folder: '../x', name: 'y' } },
      { by: 'ok', pinned: true, link: { view: 'other' as never, folder: 'a', name: 'b' } },
    ],
  })
  assertEquals(bad.length, 7, bad.join(' '))
  assert(validateConfiguration({ uses: 'no' as never }).length === 1)
  assert(validateConfiguration({ uses: Array.from({ length: 20001 }, () => ({ by: 'a', pinned: false, sha256: sha })) })[0].includes('20000'))
})
