import { tmpdir } from 'node:os'
import { link, lstat, mkdir, mkdtemp, rm, stat, symlink, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { assert, assertEquals, assertRejects } from '@weightroom/core/test-assert'
import { join } from 'node:path'
import type { ModelRecord } from '../../core/mod.ts'
import { measureStorage, openLibrary, planRemoval, removeStorage, scopeReport, StorageRequestError } from '../mod.ts'
import { makeRecord, seedRecord } from './fixtures.ts'

const MIB = 1024 * 1024

/** What the disk charges for a path (allocated blocks), so the expectations hold on any filesystem. */
async function onDisk(path: string): Promise<number> {
  const info = await lstat(path)
  return info.blocks != null ? info.blocks * 512 : info.size
}

async function write(home: string, rel: string, size: number, fill = 1): Promise<string> {
  const path = join(home, rel)
  await mkdir(join(path, '..'), { recursive: true })
  await writeFile(path, new Uint8Array(size).fill(fill))
  return path
}

function record(id: string, over: Partial<ModelRecord> = {}, sha: string | null = null): ModelRecord {
  return makeRecord({
    id, name: `Model ${id}`,
    files: [{ path: `store/${id}/model.safetensors`, name: 'model.safetensors', size: MIB, sha256: sha, role: 'model', format: 'safetensors' }],
    links: [{ view: 'comfyui', folder: 'loras', name: `${id}.safetensors` }],
    ...over,
  })
}

async function fixture(records: ModelRecord[], sizes: Record<string, number> = {}) {
  const home = await mkdtemp(join(tmpdir(), 'weightroom-storage-'))
  for (const item of records) {
    await seedRecord(home, item)
    await write(home, item.files[0].path, sizes[item.id] ?? MIB, item.id.charCodeAt(item.id.length - 1))
  }
  const library = await openLibrary(home, { create: true })
  library.config.views.comfyui.mode = 'hardlink'
  await library.syncViews()
  const measure = async (options: Partial<Parameters<typeof measureStorage>[2]> = {}) =>
    await measureStorage(home, await library.allRecords(), { viewEntries: library.viewEntries(), ...options })
  return { home, library, measure, done: () => rm(home, { recursive: true, force: true }) }
}

test('measureStorage: a store file and its hard-linked view entry are one inode, counted once', async () => {
  const { home, measure, done } = await fixture([record('01A00000000000000000000001')])
  try {
    const { report } = await measure()
    const file = await onDisk(join(home, 'store/01A00000000000000000000001/model.safetensors'))
    const view = await lstat(join(home, 'views/comfyui/loras/01A00000000000000000000001.safetensors'))
    assertEquals(view.nlink, 2)
    const [item] = report.records
    assertEquals(item.bytes >= file, true)
    assertEquals(item.sharedBytes, 0)
    assertEquals(item.missingFiles, 0)
    assertEquals(item.links.length, 1)
    // the model's bytes: the file once (plus its folder), never twice
    assert(item.bytes < 2 * file, `${item.bytes} vs ${file}`)
    assertEquals(report.totals.models, item.bytes)
    assertEquals(report.totals.home >= report.totals.models, true)
    assertEquals(report.totals.home, report.totals.models + report.totals.metadata + report.totals.leftovers)
    assertEquals(report.byKind[0].id, 'lora')
    assertEquals(report.byKind[0].label, 'LoRA')
    assertEquals(report.byFamily[0].count, 1)
    assertEquals(report.bySource[0].id, 'url')
  } finally {
    await done()
  }
})

test('measureStorage + planRemoval: a blob two records share is freed only when both go', async () => {
  const a = record('01A00000000000000000000001')
  const b = record('01B00000000000000000000002')
  const { home, library, measure, done } = await fixture([a, b])
  try {
    // B's file is A's file: one inode in two store folders
    await rm(join(home, b.files[0].path), { force: true })
    await link(join(home, a.files[0].path), join(home, b.files[0].path))
    await library.syncViews()
    // and each has a file of its own
    await write(home, 'store/01A00000000000000000000001/extra.bin', MIB, 7)
    await write(home, 'store/01B00000000000000000000002/extra.bin', 2 * MIB, 8)
    for (const [item, name, size] of [[a, 'extra.bin', MIB], [b, 'extra.bin', 2 * MIB]] as const) {
      await seedRecord(home, { ...item, files: [...item.files, { path: `store/${item.id}/${name}`, name, size, sha256: null, role: 'other', format: 'other' }] })
    }
    const m = await measure()
    const blob = await onDisk(join(home, a.files[0].path))
    const byId = new Map(m.report.records.map((item) => [item.id, item]))
    assertEquals(byId.get(a.id)!.sharedBytes, blob)
    assertEquals(byId.get(a.id)!.sharedWith, [b.id])
    assertEquals(byId.get(b.id)!.sharedWith, [a.id])
    assertEquals(byId.get(a.id)!.duplicateOf, [], 'a shared inode is not a duplicate')
    const ownA = byId.get(a.id)!.bytes
    const ownB = byId.get(b.id)!.bytes

    const onlyA = planRemoval(m, [a.id], [])
    assertEquals(onlyA.items[0].frees, ownA)
    assertEquals(onlyA.items[0].keeps, blob)
    assertEquals(onlyA.frees, ownA)

    const both = planRemoval(m, [a.id, b.id], [])
    assertEquals(both.frees, ownA + ownB + blob)
    assertEquals(both.items.reduce((sum, item) => sum + item.frees, 0), both.frees, 'the blob is counted once, on the first item')
    assertEquals(both.items.reduce((sum, item) => sum + item.keeps, 0), 0)
    assertEquals(planRemoval(m, ['nope'], []).unknown, ['nope'])
  } finally {
    await done()
  }
})

test('planRemoval: a converted copy goes with its source; the same sha256 on another inode is not freed by the other', async () => {
  const sha = 'c'.repeat(64)
  const src = record('01A00000000000000000000001', {}, sha)
  const copy = record('01B00000000000000000000002', { origin: { via: 'convert', at: '2026-01-01', from: src.id, recipe: 'fp8' }, links: [] })
  const twin = record('01C00000000000000000000003', {}, sha)
  const { home, measure, done } = await fixture([src, copy, twin])
  try {
    const m = await measure()
    const byId = new Map(m.report.records.map((item) => [item.id, item]))
    assertEquals(byId.get(src.id)!.copies, [copy.id])
    assertEquals(byId.get(copy.id)!.copyOf, src.id)
    assertEquals(byId.get(src.id)!.duplicateOf, [twin.id])
    assertEquals(byId.get(twin.id)!.duplicateOf, [src.id])
    const plan = planRemoval(m, [src.id, copy.id], [])
    assertEquals(plan.items.length, 1, 'the copy is part of its source')
    assertEquals(plan.items[0].copies, [{ id: copy.id, name: copy.name }])
    assertEquals(plan.frees, byId.get(src.id)!.bytes + byId.get(copy.id)!.bytes + byId.get(src.id)!.extraBytes + byId.get(copy.id)!.extraBytes)
    assertEquals(planRemoval(m, [twin.id], []).frees, byId.get(twin.id)!.bytes, 'the twin frees only its own copy')
    assert(home.length > 0)
  } finally {
    await done()
  }
})

test('measureStorage: a link held outside the home frees nothing and counts as shared', async () => {
  const a = record('01A00000000000000000000001')
  const { home, measure, done } = await fixture([a])
  const elsewhere = await mkdtemp(join(home, '..', 'weightroom-outside-'))
  try {
    await link(join(home, a.files[0].path), join(elsewhere, 'kept.safetensors'))
    const m = await measure()
    const item = m.report.records[0]
    assert(item.sharedBytes >= MIB)
    assertEquals(planRemoval(m, [a.id], []).items[0].keeps, item.sharedBytes)
    assert(planRemoval(m, [a.id], []).frees < MIB)
  } finally {
    await rm(elsewhere, { recursive: true, force: true })
    await done()
  }
})

test('measureStorage: uses, last asked and missing files', async () => {
  const sha = 'd'.repeat(64)
  const a = record('01A00000000000000000000001', {}, sha)
  const b = record('01B00000000000000000000002', {
    files: [{ path: 'store/01B00000000000000000000002/gone.safetensors', name: 'gone.safetensors', size: 1, sha256: null, role: 'model', format: 'safetensors' }],
  })
  const { measure, done } = await fixture([a])
  try {
    const m = await measure({
      uses: [{ by: 'AIStudio · image stage', pinned: true, sha256: sha }, { by: 'A picker', pinned: false, link: a.links[0] }],
      lastAsked: new Map([[a.id, '2026-11-01T00:00:00.000Z']]),
    })
    const item = m.report.records[0]
    assertEquals(item.uses, [{ by: 'AIStudio · image stage', pinned: true }, { by: 'A picker', pinned: false }])
    assertEquals(item.lastAskedAt, '2026-11-01T00:00:00.000Z')
    assertEquals(planRemoval(m, [a.id], []).pinned, [a.id])
    const withMissing = await measureStorage(m.report.home, [a, b], { viewEntries: [] })
    assertEquals(withMissing.report.records.find((r) => r.id === b.id)!.missingFiles, 1)
  } finally {
    await done()
  }
})

test('measureStorage: variant, parents, children, hostWants and folder', async () => {
  const source = record('01A00000000000000000000001', {
    classification: { kind: 'diffusion-model', family: 'qwen-image-2.1', format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] },
    links: [{ view: 'comfyui', folder: 'diffusion_models/qwen', name: 'a.safetensors' }],
  })
  const copy = record('01B00000000000000000000002', { origin: { via: 'convert', at: '2026-11-01T00:00:00.000Z', from: source.id, recipe: 'int8-convrot' } })
  const lora = record('01C00000000000000000000003', {
    classification: { kind: 'lora', family: 'sdxl', format: 'safetensors', precision: null, confidence: 0.9, claims: [], conflicts: [] },
  })
  const merge = record('01D00000000000000000000004', {
    origin: {
      via: 'merge', at: '2026-11-01T00:00:00.000Z', recipe: {},
      parents: [
        { sha256: 'a'.repeat(64), record: source.id, name: 'Base', role: 'base' },
        { sha256: 'b'.repeat(64), record: '01GONE0000000000000000000Z', name: 'Gone', role: 'model' },
        { sha256: 'c'.repeat(64), name: 'Unknown', role: 'lora' },
      ],
    },
  })
  const forged = record('01E00000000000000000000005', {
    origin: { via: 'forge', at: '2026-11-01T00:00:00.000Z', recipe: {}, parents: [{ sha256: 'a'.repeat(64), record: source.id, name: 'Base', strength: 1, components: {} }] },
  })
  const { measure, done } = await fixture([source, copy, lora, merge, forged])
  try {
    const all = await measure()
    const by = (id: string) => all.report.records.find((item) => item.id === id)!
    assertEquals(by(copy.id).variant, { recipe: 'int8-convrot', label: 'INT8 ConvRot' })
    assertEquals(by(source.id).variant, null)
    assertEquals(by(merge.id).parents, [
      { id: source.id, name: 'Base', role: 'base' },
      { id: null, name: 'Gone', role: 'model' },
      { id: null, name: 'Unknown', role: 'lora' },
    ])
    assertEquals(by(forged.id).parents, [{ id: source.id, name: 'Base', role: 'lora' }])
    assertEquals(by(source.id).children, [merge.id, forged.id].sort())
    assertEquals(by(source.id).copies, [copy.id])
    assertEquals(by(lora.id).children, [])
    assertEquals(by(source.id).folder, 'diffusion_models')
    assertEquals(by(lora.id).folder, 'loras')
    assert(all.report.records.every((item) => item.hostWants), 'no rules: everything is wanted')

    const some = await measure({
      configuration: { rules: [{ kinds: ['diffusion-model'], families: [{ is: 'qwen-image-2.1' }] }] },
    })
    const wants = Object.fromEntries(some.report.records.map((item) => [item.id, item.hostWants]))
    assertEquals(wants[source.id], true)
    assertEquals(wants[lora.id], false)
  } finally {
    await done()
  }
})

test('measureStorage: leftovers are listed with what keeps them', async () => {
  const a = record('01A00000000000000000000001')
  const { home, measure, done } = await fixture([a])
  try {
    await write(home, 'store/01ORPHAN/model.bin', MIB)
    await write(home, 'store/01A00000000000000000000001/stray.txt', 4096)
    await write(home, 'inbox/forge/lora.safetensors', 2 * MIB)
    await write(home, 'cache/thumbs/abc', 4096)
    await write(home, 'cache/sources.sqlite', 4096)
    await write(home, 'cards/01GONE.md', 10)
    await write(home, 'media/01GONE/p.png', 10)
    await write(home, 'views/comfyui/loras/mine.safetensors', 4096)
    await symlink('../nowhere.safetensors', join(home, 'views/comfyui/loras/dead.safetensors'))
    // partials: one a paused download keeps, one nobody owns
    const state = (dest: string) => JSON.stringify({ schema: 1, dest, size: 6_000_000_000, rangeSize: 1_000_000_000, ranges: [true, true, true, false, false, false], mode: 'ranged' })
    await write(home, 'transfers/aaa.partial', MIB)
    await writeFile(join(home, 'transfers/aaa.state.json'), state(join(home, 'store/01PAUSED/x.safetensors')), 'utf8')
    await write(home, 'transfers/bbb.partial', MIB)
    await writeFile(join(home, 'transfers/bbb.state.json'), state(join(home, 'store/01OLD/x.safetensors')), 'utf8')
    await writeFile(join(home, 'transfers/bbb.lock'), '{}', 'utf8')

    const m = await measure({ downloads: new Map([['01PAUSED', 'paused'], ['01WRITING', 'running']]), now: () => Date.parse('2026-11-19T00:00:00Z') })
    const by = new Map(m.report.leftovers.map((item) => [item.path, item]))
    assertEquals(by.get('store/01ORPHAN')!.kind, 'orphan')
    assertEquals(by.get('store/01ORPHAN')!.removable, true)
    assertEquals(by.get('store/01A00000000000000000000001/stray.txt')!.kind, 'orphan')
    assertEquals(by.get('inbox/forge/lora.safetensors')!.kind, 'inbox')
    assert(by.get('inbox/forge/lora.safetensors')!.note.includes('never saved'))
    assertEquals(by.get('cache/thumbs')!.removable, true)
    assertEquals(by.get('cache/sources.sqlite')!.removable, false)
    assertEquals(by.get('cards/01GONE.md')!.kind, 'orphan')
    assertEquals(by.get('media/01GONE')!.kind, 'orphan')
    assertEquals(by.get('views/comfyui/loras/mine.safetensors')!.kind, 'broken-link')
    assertEquals(by.get('views/comfyui/loras/dead.safetensors')!.note, 'A link to a file that is gone.')
    assertEquals([...by.keys()].filter((path) => path.startsWith('views/')).length, 2, 'the real entry of the model is no leftover')
    const paused = by.get('transfers/aaa.partial')!
    assertEquals(paused.removable, false)
    assertEquals(paused.note, 'Paused download keeps this, 3.0 GB of 6.0 GB.')
    const old = by.get('transfers/bbb.partial')!
    assertEquals(old.removable, true)
    assert(old.bytes > MIB, 'the group counts all its files')
    assert(old.note.startsWith('Partial download, 3.0 GB of 6.0 GB, untouched since '), old.note)

    // a folder a running download is filling is not an orphan to remove
    await write(home, 'store/01WRITING/first.bin', 10)
    const during = await measure({ downloads: new Map([['01WRITING', 'running']]) })
    assertEquals(during.report.leftovers.find((item) => item.path === 'store/01WRITING')!.removable, false)

    assertEquals(m.report.totals.leftovers, m.report.leftovers.reduce((sum, item) => sum + item.bytes, 0))
    assertEquals(m.report.totals.home, m.report.totals.models + m.report.totals.metadata + m.report.totals.leftovers)
    assertEquals(m.report.disk === null || m.report.disk.total > 0, true)
  } finally {
    await done()
  }
})

test('scopeReport: hidden records are counted, not listed; the totals stay the whole home', async () => {
  const { measure, done } = await fixture([record('01A00000000000000000000001'), record('01B00000000000000000000002')])
  try {
    const m = await measure()
    const scoped = scopeReport(m, (id) => id.startsWith('01A')).report
    assertEquals(scoped.records.length, 1)
    assertEquals(scoped.hidden.count, 1)
    assert(scoped.hidden.bytes > 0)
    assertEquals(scoped.totals, m.report.totals)
    assertEquals(scoped.byKind[0].count, 1)
  } finally {
    await done()
  }
})

test('removeStorage: removes a model (record, files, view link, index row) and leftovers; refuses pinned, unlisted and escaping paths', async () => {
  const sha = 'e'.repeat(64)
  const a = record('01A00000000000000000000001', {}, sha)
  const b = record('01B00000000000000000000002')
  const { home, library, measure, done } = await fixture([a, b])
  try {
    await write(home, 'inbox/merge/m.safetensors', MIB)
    await write(home, 'store/01ORPHAN/model.bin', MIB)
    const m = await measure({ uses: [{ by: 'AIStudio', pinned: true, sha256: sha }] })

    const pinned = await assertRejects(() => removeStorage(home, library, m, { ids: [a.id] }), StorageRequestError)
    assert(pinned.message.includes(a.name))
    await assertRejects(() => removeStorage(home, library, m, { leftovers: ['records/' + b.id + '.json'] }), StorageRequestError)
    await assertRejects(() => removeStorage(home, library, m, { leftovers: ['../etc'] }), StorageRequestError)
    await assertRejects(() => removeStorage(home, library, m, { leftovers: ['cache/sources.sqlite'] }), StorageRequestError)
    assert((await stat(join(home, a.files[0].path))).isFile(), 'nothing was removed by the refusals')

    const seen: string[] = []
    const result = await removeStorage(home, library, m, { ids: [a.id, b.id], leftovers: ['inbox/merge/m.safetensors', 'store/01ORPHAN'], force: true }, {
      progress: (progress) => seen.push(`${progress.itemsDone}/${progress.itemsTotal} ${progress.current}`),
    })
    assertEquals(result.plan.items.length, 2)
    assertEquals(result.freed, result.plan.frees)
    assertEquals(seen[0], '0/4 ')
    assertEquals(seen[seen.length - 1], '4/4 ')
    assertEquals(await library.get(a.id), null)
    assertEquals((await library.list({ limit: 10 })).total, 0)
    for (const gone of ['store/01A00000000000000000000001', 'store/01ORPHAN', 'inbox/merge/m.safetensors', `records/${a.id}.json`, 'views/comfyui/loras/01A00000000000000000000001.safetensors']) {
      await assertRejects(() => lstat(join(home, gone)))
    }
    assertEquals(library.viewEntries().length, 0)
    const after = await measure()
    assertEquals(after.report.records.length, 0)
    assert(after.report.totals.home < m.report.totals.home)
  } finally {
    await done()
  }
})
