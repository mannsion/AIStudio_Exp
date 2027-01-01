import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { copyInto, pictureAdapter, pictureAt, readPicture, registerPictureAdapter, updatePicture } from '../../src/server/pictures/registry.ts'
import { pictureAnnouncer } from '../../src/server/pictures/registry.ts'
import type { PictureAdapter } from '../../src/server/pictures/types.ts'
import type { PictureMetadata, PictureRef, StoredPicture } from '../../src/lib/pictures/types.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'

/** The picture registry: prefix lookup, replacing an adapter, reading and updating through one, announcing, copies. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const PNG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3])

/** A fake plugin: pictures are `<prefix><id>/image.png`, their stored blocks live in memory. */
function fakeAdapter(source: string, prefix: string): PictureAdapter & { stored: Map<string, StoredPicture> } {
  const stored = new Map<string, StoredPicture>()
  return {
    source, plugin: 'fake', prefixes: [prefix], stored,
    refOf: (path) => { const match = new RegExp(`^${prefix}([^/]+)/image\\.png$`).exec(path); return match ? { source, ref: match[1] } : null },
    pathOf: (ref) => ref.source === source ? `${prefix}${ref.ref}/image.png` : null,
    metadata: async (_store, ref) => stored.has(ref.ref)
      ? { schema: 'aistudio.picture/1', ref, label: `picture ${ref.ref}`, width: 8, height: 8, bytes: PNG.length, contentType: 'image/png', createdAt: 1, made: null, ...stored.get(ref.ref)! } as PictureMetadata
      : null,
    update: async (_store, ref, patch) => {
      const current = stored.get(ref.ref)
      if (!current) return false
      stored.set(ref.ref, { ...current, ...patch })
      return true
    },
  }
}

async function fixture() {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-pictures-'))
  const store = createDiskFileStore(root)
  const announced: { workspaceId: string; key: string }[] = []
  const original = pictureAnnouncer.announce
  pictureAnnouncer.announce = async (workspaceId, key) => { announced.push({ workspaceId, key }) }
  return { store, announced, cleanup: async () => { pictureAnnouncer.announce = original; await rm(root, { recursive: true, force: true }) } }
}

test('pictureAt finds the adapter by prefix and refOf, and ignores other files', () => {
  registerPictureAdapter(fakeAdapter('t-one', 'tone/'))
  registerPictureAdapter(fakeAdapter('t-two', 'ttwo/'))
  const found = pictureAt('ttwo/abc/image.png')
  assert(found?.adapter.source === 't-two' && found.ref.source === 't-two' && found.ref.ref === 'abc')
  assert(pictureAt('tone/abc/image.png')?.adapter.source === 't-one')
  assert(pictureAt('tone/abc/thumb.png') === null, 'under the prefix but not a picture')
  assert(pictureAt('elsewhere/abc/image.png') === null, 'no prefix matches')
})

test('registering a source again replaces its adapter', () => {
  const first = fakeAdapter('t-replace', 'trep/')
  const second = fakeAdapter('t-replace', 'trep/')
  registerPictureAdapter(first)
  assert(pictureAdapter('t-replace') === first)
  registerPictureAdapter(second)
  assert(pictureAdapter('t-replace') === second && pictureAt('trep/x/image.png')?.adapter === second)
  assert(pictureAdapter('t-never') === null)
})

test('readPicture gives the PNG and metadata, and null for a gone or unknown picture', async () => {
  const f = await fixture()
  try {
    const adapter = fakeAdapter('t-read', 'tread/')
    registerPictureAdapter(adapter)
    adapter.stored.set('a', { origin: { by: 'generated' }, lineage: [] })
    await f.store.write('tread/a/image.png', PNG, 'image/png', 1e6)
    const read = await readPicture(f.store, { source: 't-read', ref: 'a' })
    assert(read && read.png.length === PNG.length && read.metadata.label === 'picture a')
    assert(await readPicture(f.store, { source: 't-read', ref: 'gone' }) === null, 'no record')
    adapter.stored.set('nofile', { origin: { by: 'generated' }, lineage: [] })
    assert(await readPicture(f.store, { source: 't-read', ref: 'nofile' }) === null, 'no file')
    assert(await readPicture(f.store, { source: 't-unknown', ref: 'a' }) === null, 'no adapter')
  } finally { await f.cleanup() }
})

test('updatePicture merges through the adapter and announces picture.changed on the workspace', async () => {
  const f = await fixture()
  try {
    const adapter = fakeAdapter('t-update', 'tupd/')
    registerPictureAdapter(adapter)
    adapter.stored.set('a', { origin: { by: 'edited' }, lineage: [] })
    const ref: PictureRef = { source: 't-update', ref: 'a' }
    const judge = { state: 'unavailable', at: 1, reason: 'none' } as const
    assert(await updatePicture(f.store, ref, { judge }, 'w1'))
    assert(adapter.stored.get('a')?.judge?.state === 'unavailable' && adapter.stored.get('a')?.origin.by === 'edited', 'merged, the rest kept')
    assert(f.announced.length === 1 && f.announced[0].workspaceId === 'w1' && f.announced[0].key === 't-update:a')
    assert(!await updatePicture(f.store, { source: 't-update', ref: 'gone' }, { judge }, 'w1'), 'gone')
    assert(!await updatePicture(f.store, { source: 't-nobody', ref: 'a' }, { judge }, 'w1'), 'no adapter')
    assert(f.announced.length === 1, 'nothing announced for what was not written')
  } finally { await f.cleanup() }
})

test('copyInto gives the PNG and a stored block with the source\'s records and one more lineage step', async () => {
  const f = await fixture()
  try {
    const adapter = fakeAdapter('t-copy', 'tcopy/')
    registerPictureAdapter(adapter)
    const vision = { version: 1, state: 'unavailable', at: 1, reason: 'off' } as const
    adapter.stored.set('a', { origin: { by: 'generated' }, lineage: [], vision })
    await f.store.write('tcopy/a/image.png', PNG, 'image/png', 1e6)
    const copy = await copyInto(f.store, { source: 't-copy', ref: 'a' }, 42)
    assert(copy && copy.png.length === PNG.length)
    assert(copy.stored.origin.by === 'generated' && copy.stored.vision === vision && !copy.stored.judge, 'kept as it was')
    assert(copy.stored.lineage.length === 1 && copy.stored.lineage[0].how === 'copied' && copy.stored.lineage[0].at === 42 && copy.stored.lineage[0].ref.ref === 'a')
    assert(await copyInto(f.store, { source: 't-copy', ref: 'gone' }) === null)
  } finally { await f.cleanup() }
})
