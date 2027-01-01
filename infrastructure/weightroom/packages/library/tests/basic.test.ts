import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, readFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertExists } from '@weightroom/core/test-assert'
import { openLibrary } from '../mod.ts'
import { makeRecord, seedRecord, seedStoreFile } from './fixtures.ts'

test('openLibrary creates weightroom.json with documented defaults', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const library = await openLibrary(home, { create: true })
  assertEquals(library.config.schema, 1)
  // new homes default both views to hardlink (docs/design.md §5): a view is mounted alone into a
  // container, so a relative symlink into the store elsewhere in the home would dangle.
  assertEquals(library.config.views, { comfyui: { mode: 'hardlink' }, llm: { mode: 'hardlink' } })
  assertEquals(library.config.familyDirs, {})
  const onDisk = JSON.parse(await readFile(`${home}/weightroom.json`, 'utf8'))
  assertEquals(onDisk.views.comfyui.mode, 'hardlink')
})

test('list/get/update/remove/findBySha256 over seeded records', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  const a = makeRecord({
    id: '01AAAAAAAAAAAAAAAAAAAAAAAA',
    name: 'Ink Wash Style',
    tags: ['style', 'ink'],
    files: [{ path: 'store/01AAAAAAAAAAAAAAAAAAAAAAAA/a.safetensors', name: 'a.safetensors', size: 1000, sha256: 'a'.repeat(64), role: 'model', format: 'safetensors' }],
    classification: { kind: 'lora', family: 'illustrious', format: 'safetensors', precision: { dominant: 'fp16', shares: {}, mixed: false }, confidence: 0.9, claims: [{ attr: 'family', value: 'illustrious', from: 'test', weight: 0.8 }], conflicts: [] },
  })
  const b = makeRecord({
    id: '01BBBBBBBBBBBBBBBBBBBBBBBB',
    name: 'Qwen Checkpoint',
    tags: ['checkpoint'],
    files: [{ path: 'store/01BBBBBBBBBBBBBBBBBBBBBBBB/b.safetensors', name: 'b.safetensors', size: 5000, sha256: 'b'.repeat(64), role: 'model', format: 'safetensors' }],
    classification: { kind: 'checkpoint', family: 'qwen-image-2.1', format: 'safetensors', precision: null, confidence: 0.8, claims: [], conflicts: [] },
    links: [{ view: 'comfyui', folder: 'checkpoints', name: 'qwen-image-2.1/b.safetensors' }],
  })
  await seedRecord(home, a)
  await seedRecord(home, b)
  // real backing files: the default home is hardlink mode, and a hard link needs a real source.
  await seedStoreFile(home, 'store/01AAAAAAAAAAAAAAAAAAAAAAAA/a.safetensors', new TextEncoder().encode('a'.repeat(1000)))
  await seedStoreFile(home, 'store/01BBBBBBBBBBBBBBBBBBBBBBBB/b.safetensors', new TextEncoder().encode('b'.repeat(5000)))

  const library = await openLibrary(home, { create: true })

  const all = await library.list({})
  assertEquals(all.total, 2)
  assertEquals(all.facets.kinds.lora, 1)
  assertEquals(all.facets.kinds.checkpoint, 1)

  const byKind = await library.list({ kind: 'lora' })
  assertEquals(byKind.total, 1)
  assertEquals(byKind.items[0].id, a.id)

  const byQ = await library.list({ q: 'qwen' })
  assertEquals(byQ.total, 1)
  assertEquals(byQ.items[0].id, b.id)

  const byTag = await library.list({ tag: 'ink' })
  assertEquals(byTag.total, 1)
  assertEquals(byTag.items[0].id, a.id)

  const got = await library.get(a.id)
  assertExists(got)
  assertEquals(got!.name, 'Ink Wash Style')

  const byHash = await library.findBySha256('b'.repeat(64))
  assertExists(byHash)
  assertEquals(byHash!.id, b.id)

  const updated = await library.update(a.id, { tags: ['style', 'ink', 'new-tag'], name: 'Ink Wash Style v2' })
  assertEquals(updated.name, 'Ink Wash Style v2')
  assert(updated.tags.includes('new-tag'))
  const reread = await library.get(a.id)
  assertEquals(reread!.tags, updated.tags)

  const overridden = await library.update(a.id, { overrides: { family: 'noobai' } })
  assertEquals(overridden.classification.family, 'noobai')
  assertEquals(overridden.overrides.family, 'noobai')

  // a tags-only save keeps format and precision (library.ts previously dropped them on every save)
  const beforeTagsOnly = await library.get(a.id)
  const tagsOnly = await library.update(a.id, { tags: ['style', 'ink', 'another-tag'] })
  assertEquals(tagsOnly.classification.format, beforeTagsOnly!.classification.format)
  assertEquals(tagsOnly.classification.precision, beforeTagsOnly!.classification.precision)

  // an override merge keeps the other overrides (set family, then set sizes — family must still hold)
  await library.update(a.id, { overrides: { family: 'noobai' } })
  const withSizes = await library.update(a.id, { overrides: { sizes: { native: [1024, 1024] } } })
  assertEquals(withSizes.overrides.family, 'noobai')
  assertEquals(withSizes.overrides.sizes, { native: [1024, 1024] })

  // a key set to null clears it, leaving the others alone
  const cleared = await library.update(a.id, { overrides: { sizes: null } })
  assertEquals(cleared.overrides.family, 'noobai')
  assertEquals(cleared.overrides.sizes, undefined)

  await library.remove(b.id, { files: false })
  const afterRemove = await library.list({})
  assertEquals(afterRemove.total, 1)
  assertEquals(await library.get(b.id), null)
})

test('nsfw: the index and summaries carry the effective flag (override, source, terms); the record keeps the source\'s word', async () => {
  const home = await mkdtemp(join(tmpdir(), 'wr-test-'))
  await seedRecord(home, makeRecord({ id: '01CCCCCCCCCCCCCCCCCCCCCCCC', name: 'PornMaster Qwen Image 2.1 Age Slider', tags: ['age', 'pornmaster', 'slider'], nsfw: false }))
  await seedRecord(home, makeRecord({ id: '01DDDDDDDDDDDDDDDDDDDDDDDD', name: 'Cinematic Photography', tags: ['style'], nsfw: false }))
  const library = await openLibrary(home, { create: true })
  const nsfwOf = async (id: string) => (await library.list({})).items.find((item) => item.id === id)!.nsfw

  assertEquals(await nsfwOf('01CCCCCCCCCCCCCCCCCCCCCCCC'), true, 'a term in the name or tags flags it')
  assertEquals(await nsfwOf('01DDDDDDDDDDDDDDDDDDDDDDDD'), false)
  const row = (id: string) => (library as unknown as { indexDb: { db: { prepare(sql: string): { get(...a: string[]): { nsfw: number } } } } }).indexDb.db.prepare('SELECT nsfw FROM records WHERE id = ?').get(id)
  assertEquals(row('01CCCCCCCCCCCCCCCCCCCCCCCC').nsfw, 1, 'the index column is the effective flag')

  const safe = await library.update('01CCCCCCCCCCCCCCCCCCCCCCCC', { overrides: { nsfw: false } })
  assertEquals([safe.nsfw, safe.overrides.nsfw], [false, false], 'the record\'s own flag is not rewritten')
  assertEquals(await nsfwOf('01CCCCCCCCCCCCCCCCCCCCCCCC'), false, 'a safe override beats the terms')
  await library.update('01DDDDDDDDDDDDDDDDDDDDDDDD', { overrides: { nsfw: true } })
  assertEquals(await nsfwOf('01DDDDDDDDDDDDDDDDDDDDDDDD'), true)
  await library.update('01CCCCCCCCCCCCCCCCCCCCCCCC', { overrides: { nsfw: null } })
  assertEquals(await nsfwOf('01CCCCCCCCCCCCCCCCCCCCCCCC'), true, 'null clears the override')
})
