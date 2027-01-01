import { tmpdir } from 'node:os'
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertRejects, assertStringIncludes } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { openLibrary } from '../mod.ts'
import { safetensorsHeader } from '../../formats/mod.ts'
import type { MergeParent, ModelRecord, RegisterInput } from '../../core/mod.ts'
import { makeRecord, seedRecord } from './fixtures.ts'

/**
 * Registering a model merged in AIStudio (`via: 'merge'`): the weights wait in `inbox/merge/`, end in the store with a record
 * of its own (source `local` by `aistudio-merge`, origin `merge`, its parents by hash), inherit what the parents say and carry
 * their cards; only the kinds a merge makes are accepted and the weights' own kind must agree. Forge registration is untouched
 * (register.test.ts).
 */

/** A tiny model file whose tensor names say nothing about its kind (`seed` makes the bytes, and so the hash, different). */
function tinyModel(seed = 1): Uint8Array {
  const names = ['layers.0.weight', 'layers.1.weight']
  const header = safetensorsHeader(names.map((name) => ({ name, dtype: 'F16', shape: [2, 2], byteLength: 8 })), { format: 'pt' })
  return new Uint8Array([...header, ...new Uint8Array(16).fill(seed)])
}

/** A tiny LoRA: its tensor names do say what it is. */
function tinyLora(seed = 1): Uint8Array {
  const names = ['diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight', 'diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight']
  const header = safetensorsHeader(names.map((name) => ({ name, dtype: 'F16', shape: [2, 2], byteLength: 8 })), { format: 'pt' })
  return new Uint8Array([...header, ...new Uint8Array(16).fill(seed)])
}

async function inboxWrite(home: string, relative: string, bytes: Uint8Array) {
  const full = join(home, 'inbox', relative)
  await mkdir(join(full, '..'), { recursive: true })
  await writeFile(full, bytes)
  return full
}

const BASE_ID = '01JBASE0000000000000000001'
const OTHER_ID = '01JOTHER000000000000000001'
const PARENTS: MergeParent[] = [
  { sha256: 'a'.repeat(64), record: BASE_ID, name: 'Base Model', version: 'v1', role: 'base', kind: 'diffusion-model', family: 'qwen-image-2.1', weight: 1 },
  { sha256: 'b'.repeat(64), name: 'Other Model', role: 'model', kind: 'diffusion-model', family: 'qwen-image-2.1', weight: 0.5, detail: { blocks: 'late' } },
  { sha256: 'c'.repeat(64), name: 'Gone LoRA', role: 'lora', weight: 0.8 },
]

function input(overrides: Partial<RegisterInput> = {}): RegisterInput {
  return {
    via: 'merge',
    file: 'merge/blend.safetensors',
    kind: 'diffusion-model',
    name: 'Blend',
    family: 'qwen-image-2.1',
    parents: PARENTS,
    recipe: { method: 'ties', params: { k: 0.2 } },
    ...overrides,
  }
}

async function seedParent(home: string, record: ModelRecord, card: string) {
  await seedRecord(home, { ...record, card: `cards/${record.id}.md` })
  await mkdir(join(home, 'cards'), { recursive: true })
  await writeFile(join(home, 'cards', `${record.id}.md`), card, 'utf8')
  await mkdir(join(home, 'store', record.id), { recursive: true })
  await writeFile(join(home, 'store', record.id, 'model.safetensors'), new Uint8Array([0]))
}

async function withLibrary(run: (ctx: { home: string; library: Awaited<ReturnType<typeof openLibrary>> }) => Promise<void>) {
  const home = await mkdtemp(join(tmpdir(), 'weightroom-register-merge-'))
  try {
    await seedParent(home, makeRecord({
      id: BASE_ID, name: 'Base Model', tags: ['anime', 'base'], triggerWords: ['basetrigger'], baseModel: 'Qwen-Image 2.1',
      license: { name: 'Open', commercialUse: ['Image', 'Rent'], derivatives: true, credit: false },
      overrides: { sizes: { native: [1328, 1328], sizes: [[1328, 1328]] }, sampling: { steps: 20, cfg: 4, sampler: 'euler', schedule: null } },
      classification: { kind: 'diffusion-model', family: 'qwen-image-2.1', format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] },
      files: [{ path: `store/${BASE_ID}/model.safetensors`, name: 'model.safetensors', size: 1, sha256: PARENTS[0].sha256, role: 'model', format: 'safetensors' }],
      links: [{ view: 'comfyui', folder: 'diffusion_models', name: 'qwen-2.1/model.safetensors' }],
    }), '# Base Model\n\nThe base card text.')
    await seedParent(home, makeRecord({
      id: OTHER_ID, name: 'Other Model', tags: ['base', 'photo'], triggerWords: ['othertrigger'], nsfw: true,
      license: { name: 'Fair', commercialUse: ['Image'], derivatives: false, credit: true },
      classification: { kind: 'diffusion-model', family: 'qwen-image-2.1', format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] },
      files: [{ path: `store/${OTHER_ID}/model.safetensors`, name: 'model.safetensors', size: 1, sha256: PARENTS[1].sha256, role: 'model', format: 'safetensors' }],
      links: [{ view: 'comfyui', folder: 'diffusion_models', name: 'qwen-2.1/other.safetensors' }],
    }), '# Other Model\n\nThe other card text.')
    const library = await openLibrary(home, { create: true })
    await run({ home, library })
  } finally {
    await rm(home, { recursive: true, force: true })
  }
}

const sink = { progress: () => {}, signal: new AbortController().signal }

test('register stores a merge from inbox/merge with its parents, inherited metadata and a card carrying the parents\' cards', () =>
  withLibrary(async ({ home, library }) => {
    const bytes = tinyModel()
    const source = await inboxWrite(home, 'merge/blend.safetensors', bytes)

    const record = await library.register(input(), sink)
    assertEquals(record.source, { type: 'local', by: 'aistudio-merge', id: record.id })
    assertEquals(record.classification.kind, 'diffusion-model')
    assertEquals(record.classification.family, 'qwen-image-2.1')
    assert(record.origin.via === 'merge')
    assertEquals(record.origin.recipe, { method: 'ties', params: { k: 0.2 } })
    assertEquals(record.origin.parents.length, 3)
    // a parent that is in the library is found by hash and gets its reference; one that is gone is kept as given
    assertEquals(record.origin.parents[1].record, OTHER_ID)
    assertEquals(record.origin.parents[1].ref, 'file:///test/model.safetensors')
    assertEquals(record.origin.parents[2], PARENTS[2])

    // the file moved into the store, hashed
    await assertRejects(() => stat(source))
    assertEquals(new Uint8Array(await readFile(library.resolvePath(record.files[0].path))), bytes)
    assertEquals((await library.findBySha256(record.files[0].sha256!))?.id, record.id)

    // inherited: trigger words (base first), tags, base model, sizes and sampling of the base parent, the strictest license, nsfw
    assertEquals(record.triggerWords, ['basetrigger', 'othertrigger'])
    assertEquals(record.tags, ['anime', 'base', 'photo'])
    assertEquals(record.baseModel, 'Qwen-Image 2.1')
    assertEquals(record.overrides.sizes?.native, [1328, 1328])
    assertEquals(record.overrides.sampling?.steps, 20)
    assertEquals(record.license?.commercialUse, ['Image'])
    assertEquals(record.license?.derivatives, false)
    assertEquals(record.license?.credit, true)
    assertEquals(record.nsfw, true)

    // the card names the method, the parents and carries their cards
    const card = await readFile(library.resolvePath(record.card!), 'utf8')
    assertStringIncludes(card, '## Lineage')
    assertStringIncludes(card, 'Merged in AIStudio (ties)')
    assertStringIncludes(card, 'Base Model (v1)')
    assertStringIncludes(card, 'weight 0.5')
    assertStringIncludes(card, '## Parent cards')
    assertStringIncludes(card, 'The base card text.')
    assertStringIncludes(card, 'Trigger words: othertrigger')

    // linked as a diffusion model, listed with its lineage
    assertEquals(record.links[0].view, 'comfyui')
    assertEquals(record.links[0].folder, 'diffusion_models')
    const listed = (await library.list({ all: true })).items.find((item) => item.id === record.id)
    assertEquals(listed?.source, 'local')
    assertEquals(listed?.mergedFrom?.method, 'ties')
    assertEquals(listed?.mergedFrom?.parents.map((parent) => parent.role), ['base', 'model', 'lora'])
    assertEquals(listed?.mergedFrom?.parents[0].record, BASE_ID)
    assertEquals(listed?.mergedFrom?.parents[2].record, undefined)
  }))

test('a merge keeps what the request gives and takes sizes and sampling the server read from the base parent', () =>
  withLibrary(async ({ home, library }) => {
    await inboxWrite(home, 'merge/own.safetensors', tinyModel(2))
    const record = await library.register(input({
      file: 'merge/own.safetensors', triggerWords: ['mine'], tags: ['x'], baseModel: 'Custom', version: 'v3', description: 'Mine',
      inherited: { sizes: { native: [1024, 1024] }, sampling: { steps: 8, cfg: 1, sampler: 'euler', schedule: null } },
    }), sink)
    assertEquals(record.triggerWords, ['mine'])
    assertEquals(record.tags, ['x'])
    assertEquals(record.baseModel, 'Custom')
    assertEquals(record.version, 'v3')
    assertEquals(record.overrides.sizes?.native, [1024, 1024])
    assertEquals(record.overrides.sampling?.steps, 8)
    assertStringIncludes(await readFile(library.resolvePath(record.card!), 'utf8'), 'Mine')
  }))

test('register refuses a merge outside the inbox, of a kind a merge does not make, of unknown family, without parents, or whose weights contradict its kind; the file stays', () =>
  withLibrary(async ({ home, library }) => {
    const source = await inboxWrite(home, 'merge/a.safetensors', tinyModel(3))
    await writeFile(join(home, 'outside.safetensors'), tinyModel(4))
    for (const file of ['../outside.safetensors', join(home, 'outside.safetensors'), 'merge/missing.safetensors']) {
      await assertRejects(() => library.register(input({ file }), sink), Error, 'register:')
    }
    await assertRejects(() => library.register(input({ file: 'merge/a.safetensors', kind: 'controlnet' }), sink), Error, 'a merge makes')
    await assertRejects(() => library.register(input({ file: 'merge/a.safetensors', kind: undefined }), sink), Error, 'a merge makes')
    await assertRejects(() => library.register(input({ file: 'merge/a.safetensors', family: 'no-such-family' }), sink), Error, 'unknown family')
    await assertRejects(() => library.register(input({ file: 'merge/a.safetensors', parents: [] }), sink), Error, 'needs its parents')
    await assertRejects(() => library.register(input({ file: 'merge/a.safetensors', parents: [{ ...PARENTS[0], role: 'nonsense' as MergeParent['role'] }] }), sink), Error, 'a role')
    await assertRejects(() => library.register(input({ file: 'merge/a.safetensors', via: 'bogus' as 'merge' }), sink), Error, 'unknown way')
    // LoRA weights are not a diffusion model
    await inboxWrite(home, 'merge/lora.safetensors', tinyLora(5))
    await assertRejects(() => library.register(input({ file: 'merge/lora.safetensors' }), sink), Error, 'look like lora')
    assertEquals((await stat(source)).isFile(), true)
    assertEquals((await stat(join(home, 'inbox', 'merge', 'lora.safetensors'))).isFile(), true)
    assertEquals((await library.list({ all: true })).total, 2)

    // weights already in the library are refused, the file stays
    await library.register(input({ file: 'merge/a.safetensors' }), sink)
    await inboxWrite(home, 'merge/b.safetensors', tinyModel(3))
    await assertRejects(() => library.register(input({ file: 'merge/b.safetensors', name: 'Again' }), sink), Error, 'already in the library as Blend')
    assertEquals((await stat(join(home, 'inbox', 'merge', 'b.safetensors'))).isFile(), true)
  }))

test('a merged LoRA registers as a lora and a merged VAE as a vae', () =>
  withLibrary(async ({ home, library }) => {
    await inboxWrite(home, 'merge/l.safetensors', tinyLora(6))
    const lora = await library.register(input({ file: 'merge/l.safetensors', kind: 'lora', name: 'Merged LoRA' }), sink)
    assertEquals(lora.classification.kind, 'lora')
    assertEquals(lora.links[0].folder, 'loras')
    await inboxWrite(home, 'merge/v.safetensors', tinyModel(7))
    const vae = await library.register(input({ file: 'merge/v.safetensors', kind: 'vae', name: 'Merged VAE' }), sink)
    assertEquals(vae.classification.kind, 'vae')
    assertEquals(vae.links[0].folder, 'vae')
  }))
