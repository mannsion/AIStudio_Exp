import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { createWorkspaceStore } from '../../src/server/storage/composite-store.ts'
import { createFolderStore } from '../../src/server/storage/folder-store.ts'
import type { StorageRoot } from '../../src/lib/storage/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const enc = (text: string) => new TextEncoder().encode(text)
const dec = (bytes: Uint8Array | null) => bytes ? new TextDecoder().decode(bytes) : null
const ROOTS: StorageRoot[] = [
  { prefix: 'scratch/', area: 'images' }, { prefix: 'assets/heroes/', area: 'images' }, { prefix: 'film/', area: 'videos' },
]

test('workspace store with areas inside the folder is exactly the folder', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-composite-'))
  try {
    const folder = createFolderStore(join(dir, 'w'), { id: 'w' })
    const store = createWorkspaceStore({ id: 'w', folder, images: null, videos: null, roots: ROOTS })
    await store.write('scratch/a.png', enc('a'), 'image/png', 10)
    await store.write('aistudio.workspace.json', enc('{}'), 'application/json', 10)
    assert(dec(await folder.read('scratch/a.png', 10)) === 'a')
    assert((await store.list('')).length === 2)
  } finally { await rm(dir, { recursive: true, force: true }) }
})

test('workspace store routes mapped roots to their area folders and merges listings, revisions and batches', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-composite-'))
  try {
    const folder = createFolderStore(join(dir, 'w'), { id: 'w' })
    const images = createFolderStore(join(dir, 'img', 'w'), { id: 'w' })
    const store = createWorkspaceStore({ id: 'w', folder, images, videos: null, roots: ROOTS })
    await store.write('scratch/s1/a.png', enc('a'), 'image/png', 10)
    await store.write('assets/heroes/h/hero.json', enc('h'), 'application/json', 10)
    await store.write('film/f.json', enc('f'), 'application/json', 10)
    await store.write('settings/x.json', enc('x'), 'application/json', 10)
    assert(dec(await images.read('scratch/s1/a.png', 10)) === 'a', 'images area holds the path as is')
    assert(await folder.read('scratch/s1/a.png', 10) === null && dec(await folder.read('film/f.json', 10)) === 'f', 'videos unset stays inside')
    assert((await store.list('')).map((file) => file.path).join() === 'assets/heroes/h/hero.json,film/f.json,scratch/s1/a.png,settings/x.json')
    assert((await store.list('assets')).map((file) => file.path).join() === 'assets/heroes/h/hero.json')
    assert((await store.list('scratch/s1')).length === 1)
    assert(await store.revision!() === (await folder.revision!()) + (await images.revision!()))
    const before = await store.revision!()
    await store.apply!([
      { path: 'scratch/s1/b.png', bytes: enc('b'), type: 'image/png', maxBytes: 10 },
      { path: 'settings/y.json', bytes: enc('y'), type: 'application/json', maxBytes: 10 },
    ])
    assert(await store.revision!() > before && dec(await images.read('scratch/s1/b.png', 10)) === 'b' && dec(await folder.read('settings/y.json', 10)) === 'y')
    assert(await store.remove('scratch', true) === 2 && await images.read('scratch/s1/a.png', 10) === null)
    assert(await store.remove('assets', true) === 1, 'removing an ancestor reaches the mapped root')
  } finally { await rm(dir, { recursive: true, force: true }) }
})
