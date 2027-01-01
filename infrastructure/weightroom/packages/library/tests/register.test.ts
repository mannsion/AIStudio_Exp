import { tmpdir } from 'node:os'
import { lstat, mkdir, mkdtemp, readFile, rm, stat, symlink, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertRejects, assertStringIncludes } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import { openLibrary } from '../mod.ts'
import { safetensorsHeader } from '../../formats/mod.ts'
import type { ForgeParent, RegisterInput } from '../../core/mod.ts'
import { makeRecord, seedRecord } from './fixtures.ts'

/**
 * Registering a LoRA forged in AIStudio: it must wait in the inbox, ends in the store with a record of its own (source
 * `local`, origin `forge`, its parents by hash), a card with a lineage section and a link in the ComfyUI view; the
 * inbox is the only place it is read from, and only LoRAs and new weights are accepted.
 */

/** A tiny LoRA (one PEFT-keyed pair of tensors); `seed` makes the bytes, and so the hash, different. */
function tinyLora(seed = 1): Uint8Array {
  const names = ['diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight', 'diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight']
  const header = safetensorsHeader(names.map((name) => ({ name, dtype: 'F16', shape: [2, 2], byteLength: 8 })), { format: 'pt' })
  const data = new Uint8Array(16).fill(seed)
  const bytes = new Uint8Array(header.length + data.length)
  bytes.set(header)
  bytes.set(data, header.length)
  return bytes
}

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1, 2, 3])

async function inboxWrite(home: string, relative: string, bytes: Uint8Array) {
  const full = join(home, 'inbox', relative)
  await mkdir(join(full, '..'), { recursive: true })
  await writeFile(full, bytes)
  return full
}

const parent: ForgeParent = { sha256: 'a'.repeat(64), record: '01JPARENT00000000000000001', name: 'Neon Noir', version: 'v2', strength: 0.8, components: { 'blocks.22.to_v': [3, 7] } }

function input(overrides: Partial<RegisterInput> = {}): RegisterInput {
  return {
    file: 'forge/knight-eyes.safetensors',
    kind: 'lora',
    name: 'Knight Eyes',
    description: 'Glossy eyes',
    card: '# Knight Eyes\n\nGlossy eyes from Neon Noir.',
    family: 'qwen-image-2.1',
    baseModel: 'Qwen-Image 2.1',
    triggerWords: ['kn1ghteyes'],
    tags: ['eyes'],
    parents: [parent],
    recipe: { rank: 8, compression: 'svd' },
    media: [{ path: 'forge/knight-eyes.png', meta: { prompt: 'a knight in rain', seed: 7, steps: 8, cfgScale: 1, sampler: 'euler' } }],
    ...overrides,
  }
}

async function withLibrary(run: (ctx: { home: string; library: Awaited<ReturnType<typeof openLibrary>> }) => Promise<void>) {
  const home = await mkdtemp(join(tmpdir(), 'weightroom-register-'))
  try {
    // the parent is in the library with a license and nsfw flag the new LoRA inherits
    await seedRecord(home, makeRecord({
      id: parent.record!, name: 'Neon Noir', nsfw: true,
      license: { name: 'Fair AI', commercialUse: ['Image'], derivatives: true, credit: true },
      files: [{ path: `store/${parent.record}/neon.safetensors`, name: 'neon.safetensors', size: 1, sha256: parent.sha256, role: 'model', format: 'safetensors' }],
    }))
    // the parent's own file exists, so syncing every view link (the parent's too) succeeds
    await mkdir(`${home}/store/${parent.record}`, { recursive: true })
    await writeFile(`${home}/store/${parent.record}/neon.safetensors`, new Uint8Array([0]))
    const library = await openLibrary(home, { create: true })
    await run({ home, library })
  } finally {
    await rm(home, { recursive: true, force: true })
  }
}

const sink = { progress: () => {}, signal: new AbortController().signal }

test('register moves a forged LoRA out of the inbox into the store and writes its record, card, media and view link', () =>
  withLibrary(async ({ home, library }) => {
    const bytes = tinyLora()
    const source = await inboxWrite(home, 'forge/knight-eyes.safetensors', bytes)
    await inboxWrite(home, 'forge/knight-eyes.png', PNG)

    const record = await library.register(input(), sink)
    assertEquals(record.source, { type: 'local', by: 'aistudio-forge', id: record.id })
    assertEquals(record.classification.kind, 'lora')
    assertEquals(record.classification.family, 'qwen-image-2.1')
    assertEquals(record.name, 'Knight Eyes')
    assertEquals(record.triggerWords, ['kn1ghteyes'])
    assertEquals(record.baseModel, 'Qwen-Image 2.1')
    assert(record.origin.via === 'forge')
    assertEquals(record.origin.recipe, { rank: 8, compression: 'svd' })
    assertEquals(record.origin.parents.length, 1)
    assertEquals(record.origin.parents[0].sha256, parent.sha256)
    // the parent's own pinned reference is filled in from its record
    assertEquals(record.origin.parents[0].ref, 'file:///test/model.safetensors')

    // the file moved: gone from the inbox, in the store, hashed
    await assertRejects(() => stat(source))
    const stored = new Uint8Array(await readFile(library.resolvePath(record.files[0].path)))
    assertEquals(stored, bytes)
    assertEquals(record.files[0].sha256?.length, 64)
    assertEquals((await library.findBySha256(record.files[0].sha256!))?.id, record.id)

    // inherited from the parent found in the library
    assertEquals(record.nsfw, true)
    assertEquals(record.license?.commercialUse, ['Image'])
    assertEquals(record.license?.derivatives, true)

    // card with a lineage section, media with its Civitai-style meta
    const card = await readFile(library.resolvePath(record.card!), 'utf8')
    assertStringIncludes(card, 'Glossy eyes from Neon Noir.')
    assertStringIncludes(card, '## Lineage')
    assertStringIncludes(card, 'Neon Noir (v2)')
    assertStringIncludes(card, 'strength 0.8')
    assertEquals(record.media.length, 1)
    assertEquals(record.media[0].role, 'preview')
    assertEquals(record.media[0].meta?.prompt, 'a knight in rain')
    assertEquals(new Uint8Array(await readFile(library.resolvePath(record.media[0].path))), PNG)

    // linked into the ComfyUI view and listed
    assertEquals(record.links, [{ view: 'comfyui', folder: 'loras', name: 'qwen-2.1/knight-eyes.safetensors' }])
    await lstat(join(home, 'views', 'comfyui', 'loras', 'qwen-2.1', 'knight-eyes.safetensors'))
    const listed = await library.list({ all: true })
    assertEquals(listed.items.map((item) => item.id).sort(), [parent.record!, record.id].sort())
    assertEquals(listed.items.find((item) => item.id === record.id)?.source, 'local')
    assertEquals(listed.items.find((item) => item.id === record.id)?.sourceRef, `local:${record.id}`)
  }))

test('register refuses a file outside the inbox, a kind other than lora, and weights already in the library; the file stays', () =>
  withLibrary(async ({ home, library }) => {
    const source = await inboxWrite(home, 'forge/a.safetensors', tinyLora(2))
    await writeFile(join(home, 'outside.safetensors'), tinyLora(3))
    await mkdir(join(home, 'elsewhere'))
    await writeFile(join(home, 'elsewhere', 'real.safetensors'), tinyLora(4))
    await symlink(join(home, 'elsewhere', 'real.safetensors'), join(home, 'inbox', 'forge', 'link.safetensors'))

    for (const file of ['../outside.safetensors', join(home, 'outside.safetensors'), 'forge/../../outside.safetensors', 'forge/link.safetensors', 'forge/missing.safetensors']) {
      await assertRejects(() => library.register(input({ file, media: [] }), sink), Error, 'register:')
    }
    await assertRejects(() => library.register(input({ file: 'forge/a.safetensors', media: [{ path: '../outside.png' }] }), sink), Error, 'outside the inbox')
    await assertRejects(() => library.register(input({ file: 'forge/a.safetensors', kind: 'checkpoint', media: [] }), sink), Error, 'only LoRAs')
    await assertRejects(() => library.register(input({ file: 'forge/a.safetensors', family: 'no-such-family', media: [] }), sink), Error, 'unknown family')
    assertEquals((await stat(source)).isFile(), true)
    assertEquals((await library.list({ all: true })).total, 1)

    const first = await library.register(input({ file: 'forge/a.safetensors', media: [] }), sink)
    // the same bytes again, under another name
    await inboxWrite(home, 'forge/b.safetensors', tinyLora(2))
    await assertRejects(() => library.register(input({ file: 'forge/b.safetensors', name: 'Again', media: [] }), sink), Error, `already in the library as ${first.name}`)
    assertEquals((await stat(join(home, 'inbox', 'forge', 'b.safetensors'))).isFile(), true)
    assertEquals((await library.list({ all: true })).total, 2)
  }))

test('register keeps a second LoRA of the same file name apart in the view, and an unknown parent is kept as given', () =>
  withLibrary(async ({ home, library }) => {
    await inboxWrite(home, 'forge/x.safetensors', tinyLora(5))
    const first = await library.register(input({ file: 'forge/x.safetensors', media: [], parents: [] }), sink)
    await inboxWrite(home, 'forge/x.safetensors', tinyLora(6))
    const stranger: ForgeParent = { sha256: 'b'.repeat(64), name: 'Gone LoRA', strength: 1, components: 'all' }
    const second = await library.register(input({ file: 'forge/x.safetensors', name: 'Second', media: [], parents: [stranger] }), sink)
    assert(first.links[0].name !== second.links[0].name)
    assert(second.origin.via === 'forge')
    assertEquals(second.origin.parents, [stranger])
    assertEquals(second.nsfw, false)
    assertEquals(second.license, undefined)
  }))
