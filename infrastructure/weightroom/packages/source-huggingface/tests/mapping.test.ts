import { readFileSync } from 'node:fs'
import { test } from 'bun:test'
import { assert, assertEquals } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { fileURLToPath as fromFileUrl } from 'node:url'
import { parseHfCard, toModelDetail, toResolution, toSearchHit } from '../mod.ts'
import type { HfModel, HfTreeEntry } from '../mod.ts'
import { README_FIXTURES } from './fixtures/readmes.ts'

const FIXTURES = fromFileUrl(new URL('./fixtures/', import.meta.url))
function loadJson<T>(name: string): T {
  return JSON.parse(readFileSync(join(FIXTURES, name), 'utf8')) as T
}
function loadText(name: string): string {
  return README_FIXTURES[name] ?? readFileSync(join(FIXTURES, name), 'utf8')
}

test('toSearchHit: a LoRA repo (Hub tag) is guessed as kind lora', () => {
  const model = loadJson<HfModel>('model-lora.json')
  const hit = toSearchHit(model)
  assertEquals(hit.source, 'hf')
  assertEquals(hit.id, 'nerijs/pixel-art-xl')
  assertEquals(hit.kind, 'lora')
  assertEquals(hit.family, 'sdxl') // base_model: stabilityai/stable-diffusion-xl-base-1.0
})

test('toModelDetail: a diffusers repo (model_index.json) is guessed as kind checkpoint', () => {
  const model = loadJson<HfModel>('model-diffusers.json')
  const detail = toModelDetail(model)
  assertEquals(detail.kind, 'checkpoint')
  assertEquals(detail.versions.length, 1)
  assertEquals(detail.url, 'https://huggingface.co/hf-internal-testing/tiny-stable-diffusion-pipe')
})

test('toModelDetail: a GGUF repo is guessed as kind llm', () => {
  const model = loadJson<HfModel>('model-gguf.json')
  const detail = toModelDetail(model)
  assertEquals(detail.kind, 'llm')
})

test('toModelDetail: the card markdown is carried through when given', () => {
  const model = loadJson<HfModel>('model-lora.json')
  const readme = loadText('readme-lora.md')
  const detail = toModelDetail(model, readme)
  assertEquals(detail.card, readme)
})

test('toModelDetail: the card images become the version gallery (absolute as given, relative resolved at the commit)', () => {
  const model = { ...loadJson<HfModel>('model-lora.json'), sha: 'c'.repeat(40) }
  const readme = '# Samples\n\n![a](./images/a.png)\n<img src="https://raw.githubusercontent.com/org/repo/main/b.webp" width="200">\n'
  const detail = toModelDetail(model, readme)
  assertEquals(detail.versions[0].images.map((image) => image.url), [
    `https://huggingface.co/nerijs/pixel-art-xl/resolve/${'c'.repeat(40)}/images/a.png`,
    'https://raw.githubusercontent.com/org/repo/main/b.webp',
  ])
  assertEquals(toModelDetail(model).versions[0].images, [], 'no card, no gallery')
})

test('toResolution: a sharded safetensors repo selects the index + shards + small configs, not everything', () => {
  const model = loadJson<HfModel>('model-sharded.json')
  const tree = loadJson<HfTreeEntry[]>('tree-sharded.json')
  const readme = loadText('readme-sharded.md')
  const card = parseHfCard(readme)
  const resolution = toResolution({ repo: 'Cloudflare/clef', commit: model.sha!, model, tree, card })
  assertEquals(resolution.source.type, 'hf')
  if (resolution.source.type === 'hf') {
    assertEquals(resolution.source.repo, 'Cloudflare/clef')
    assertEquals(resolution.source.paths.includes('model.safetensors.index.json'), true)
    assertEquals(resolution.source.paths.includes('joint_head.safetensors'), false)
  }
  assertEquals(resolution.kind, 'llm') // transformers + safetensors shards, no model_index.json/gguf
  // base_model: 'Qwen/Qwen3.8-27B' isn't in core's qwen3 family aliases (hfBaseModel lists only
  // 'Qwen/Qwen3-8B'/'-Base'; hfTags only 'qwen3', not this repo's 'qwen3.8'/'qwen3_5' tags) — a
  // real core data-table gap noted in the report, not a mapping bug; this asserts current reality.
  assertEquals(resolution.family, null)
  assert(resolution.meta.card?.startsWith('---\n'))
})

test('toResolution: a diffusers repo resolution selects the whole tree', () => {
  const model = loadJson<HfModel>('model-diffusers.json')
  const tree = loadJson<HfTreeEntry[]>('tree-diffusers.json')
  const card = parseHfCard('')
  const resolution = toResolution({ repo: model.id, commit: model.sha!, model, tree, card })
  assertEquals(resolution.kind, 'checkpoint')
  assertEquals(resolution.selected.length, tree.length)
})

test('toResolution: a GGUF repo with mmproj selects one quant plus the projector', () => {
  const model = loadJson<HfModel>('model-gguf-mmproj.json')
  const tree = loadJson<HfTreeEntry[]>('tree-gguf-mmproj.json')
  const card = parseHfCard('')
  const resolution = toResolution({ repo: model.id, commit: model.sha!, model, tree, card })
  assertEquals(resolution.kind, 'llm')
  const selected = new Set(resolution.selected)
  assertEquals([...selected].some((p) => p.toLowerCase().includes('mmproj')), true)
  assertEquals(selected.has('gemma-3-4b-it-Q4_K_M.gguf'), true)
})

test('toResolution: an explicit requestedPath overrides the default selection', () => {
  const model = loadJson<HfModel>('model-gguf.json')
  const tree = loadJson<HfTreeEntry[]>('tree-gguf.json')
  const card = parseHfCard('')
  const resolution = toResolution({ repo: model.id, commit: model.sha!, model, tree, card, requestedPath: 'google_gemma-3-1b-it-qat-Q8_0.gguf' })
  assertEquals(resolution.selected, ['google_gemma-3-1b-it-qat-Q8_0.gguf'])
})

test('toResolution: trigger words come from the card\'s instance_prompt when present', () => {
  const model = loadJson<HfModel>('model-lora.json')
  const tree = loadJson<HfTreeEntry[]>('tree-lora.json')
  const card = parseHfCard(loadText('readme-lora.md'))
  const resolution = toResolution({ repo: model.id, commit: model.sha!, model, tree, card })
  assertEquals(resolution.meta.triggerWords, ['pixel art'])
  assertEquals(resolution.selected, ['pixel-art-xl.safetensors'])
})

test('toResolution: a root-single pick (sdxl-vae shape) still offers every repo file, selecting only the winner', () => {
  const model: HfModel = {
    id: 'stabilityai/sdxl-vae',
    sha: 'deadbeef',
    tags: ['diffusers'],
    library_name: 'diffusers',
    cardData: { base_model: 'stabilityai/stable-diffusion-xl-base-1.0' },
  }
  const tree: HfTreeEntry[] = [
    { type: 'file', oid: 'a', path: '.gitattributes', size: 1649 },
    { type: 'file', oid: 'b', path: 'README.md', size: 2000 },
    { type: 'file', oid: 'c', path: 'config.json', size: 551 },
    { type: 'file', oid: 'd', path: 'diffusion_pytorch_model.bin', size: 334643276, lfs: { oid: 'bin-sha', size: 334643276 } },
    { type: 'file', oid: 'e', path: 'diffusion_pytorch_model.safetensors', size: 334641190, lfs: { oid: 'st-sha', size: 334641190 } },
    { type: 'file', oid: 'f', path: 'sdxl_vae.safetensors', size: 334641162, lfs: { oid: 'vae-sha', size: 334641162 } },
  ]
  const card = parseHfCard('')
  const resolution = toResolution({ repo: model.id, commit: model.sha!, model, tree, card })
  // every repo file is still offered (for a human/UI to override), not pruned down to the winner
  assertEquals(resolution.files.length, tree.length)
  // but only the root VAE file is selected by default — not the diffusers-component duplicate
  assertEquals(resolution.selected, ['sdxl_vae.safetensors'])
  if (resolution.source.type === 'hf') assertEquals(resolution.source.paths, ['sdxl_vae.safetensors'])
  // kind/family claims reflect the real repo-level signals (diffusers tag → kind, base_model →
  // family), unaffected by which file within it happened to win the root-single tiebreak
  assertEquals(resolution.family, 'sdxl')
  assertEquals(resolution.claims.some((c) => c.attr === 'family' && c.value === 'sdxl'), true)
})

test('toResolution: RemoteFile carries sha256 from lfs.oid and gitOid only for non-LFS files', () => {
  const model = loadJson<HfModel>('model-sharded.json')
  const tree = loadJson<HfTreeEntry[]>('tree-sharded.json')
  const card = parseHfCard('')
  const resolution = toResolution({ repo: model.id, commit: model.sha!, model, tree, card })
  const shard = resolution.files.find((f) => f.path === 'model-00001-of-00012.safetensors')!
  assert(shard.sha256 && shard.sha256.length === 64)
  assertEquals(shard.gitOid, undefined) // LFS file — git oid would point at the pointer text, not the content
  const gitattributes = resolution.files.find((f) => f.path === '.gitattributes')!
  assertEquals(gitattributes.sha256, null)
  assert(gitattributes.gitOid)
})

test('toSearchHit: an H3 LoRA repo (base_model MiniMaxAI/MiniMax-H3, tag minimax-h3) is a minimax-h3 lora', () => {
  const model = { ...loadJson<HfModel>('model-lora.json'), id: 'someone/h3-style', tags: ['lora', 'minimax-h3'], cardData: { base_model: 'MiniMaxAI/MiniMax-H3' } }
  const hit = toSearchHit(model)
  assertEquals([hit.kind, hit.family], ['lora', 'minimax-h3'])
})
