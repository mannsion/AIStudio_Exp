import { tmpdir } from 'node:os'
import { test } from 'bun:test'
import { mkdir, mkdtemp, readFile, readdir, rename, rm, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { createFolderStore, STORE_META } from '../../src/server/storage/folder-store.ts'
import { createWorkspaceRegistry, WORKSPACE_FILE } from '../../src/server/storage/registry.ts'
import type { StoragePaths, StorageRoot, StorageSettings } from '../../src/lib/storage/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const ROOTS: StorageRoot[] = [{ prefix: 'scratch/', area: 'images' }, { prefix: 'film/', area: 'videos' }]

async function withRegistry(run: (context: { dir: string; registry: ReturnType<typeof createWorkspaceRegistry>; settings: StorageSettings }) => Promise<void>) {
  const dir = await mkdtemp(join(tmpdir(), 'aistudio-registry-'))
  try {
    const settings: StorageSettings = { workspaces: null, images: null, videos: null }
    const global = createFolderStore(join(dir, 'root', 'global'), { id: 'global' })
    const paths = (): StoragePaths => ({
      root: join(dir, 'root'), rootSource: 'env', defaultRoot: join(dir, 'root'), pointerFile: join(dir, 'cfg', 'storage.json'), pendingRoot: null,
      global: join(dir, 'root', 'global'), workspaces: settings.workspaces ?? join(dir, 'root', 'workspaces'), images: settings.images, videos: settings.videos,
    })
    const registry = createWorkspaceRegistry({ global: () => global, paths, settings: () => settings, roots: () => ROOTS, probeMs: 500 })
    await run({ dir, registry, settings })
  } finally { await rm(dir, { recursive: true, force: true }) }
}

test('registry creates workspaces with default folders, deduped slugs and inside areas', async () => {
  await withRegistry(async ({ dir, registry }) => {
    const first = await registry.create({ name: 'My Film!' })
    const second = await registry.create({ name: 'My Film!' })
    assert(first.paths.folder === join(dir, 'root', 'workspaces', 'my-film') && second.paths.folder.endsWith('my-film-2'))
    assert(first.paths.images === null && first.paths.videos === null && first.state === 'ready' && first.problem === null)
    const definition = JSON.parse(await readFile(join(first.paths.folder, WORKSPACE_FILE), 'utf8'))
    assert(definition.id === first.id && definition.name === 'My Film!' && Array.isArray(definition.folders))
    assert((await registry.list()).length === 2 && (await registry.get(first.id))?.name === 'My Film!')
    assert((await registry.rename(first.id, 'Renamed')).name === 'Renamed')
    await registry.markOpened(first.id)
    assert((await registry.get(first.id))?.lastOpenedAt !== null)
  })
})

test('registry area defaults come from the settings and overrides are used as given', async () => {
  await withRegistry(async ({ dir, registry, settings }) => {
    await mkdir(join(dir, 'media'))
    settings.images = join(dir, 'media', 'images')
    settings.videos = join(dir, 'media', 'videos')
    const standard = await registry.create({ name: 'Alpha' })
    assert(standard.paths.images === join(dir, 'media', 'images', 'alpha') && standard.paths.videos === join(dir, 'media', 'videos', 'alpha'))
    const custom = await registry.create({ name: 'Beta', paths: { images: join(dir, 'elsewhere'), videos: null } })
    assert(custom.paths.images === join(dir, 'elsewhere') && custom.paths.videos === null)
    assert(custom.state === 'ready')
  })
})

test('registry refuses non-empty folders and previews problems without creating anything', async () => {
  await withRegistry(async ({ dir, registry }) => {
    const busy = join(dir, 'busy')
    await mkdir(busy)
    await writeFile(join(busy, 'file.txt'), 'x')
    const preview = await registry.preview({ name: 'Busy', paths: { folder: busy } })
    assert(preview.problems.length === 1 && preview.problems[0].includes('not empty'))
    let refused = false
    try { await registry.create({ name: 'Busy', paths: { folder: busy } }) } catch { refused = true }
    assert(refused && (await registry.list()).length === 0)
    const made = await registry.create({ name: 'Real' })
    const again = await registry.preview({ name: 'x', paths: { folder: made.paths.folder } })
    assert(again.problems.some((problem) => problem.includes('Add existing')))
    assert(await stat(join(dir, 'root', 'workspaces', 'busy')).then(() => false, () => true))
  })
})

test('registry marks a workspace unavailable when its folder is gone and ready again after it returns', async () => {
  await withRegistry(async ({ dir, registry }) => {
    const entry = await registry.create({ name: 'Drive' })
    const hidden = join(dir, 'hidden')
    await rename(entry.paths.folder, hidden)
    const gone = await registry.refresh(entry.id)
    assert(gone.state === 'unavailable' && gone.problem?.includes(entry.paths.folder), gone.problem ?? '')
    let deleted = false
    try { await registry.delete(entry.id) } catch { deleted = true }
    assert(deleted, 'an unavailable workspace cannot be deleted')
    await rename(hidden, entry.paths.folder)
    assert((await registry.refresh(entry.id)).state === 'ready')
    const moved = await registry.relocate(entry.id, { folder: join(dir, 'nowhere') })
    assert(moved.state === 'unavailable')
    assert((await registry.relocate(entry.id, { folder: entry.paths.folder })).state === 'ready')
    await registry.forget(entry.id)
    assert((await registry.list()).length === 0 && await stat(entry.paths.folder).then(() => true, () => false), 'forget keeps the files')
  })
})

test('registry adds an existing folder, assigning an id when it has none', async () => {
  await withRegistry(async ({ dir, registry }) => {
    const folder = join(dir, 'old')
    await mkdir(folder)
    await writeFile(join(folder, WORKSPACE_FILE), JSON.stringify({ version: 1, name: 'Old one', folders: [] }))
    const added = await registry.add(folder)
    assert(added.name === 'Old one' && added.state === 'ready' && added.id)
    assert(JSON.parse(await readFile(join(folder, WORKSPACE_FILE), 'utf8')).id === added.id)
    assert((await registry.add(folder)).id === added.id, 'adding twice finds the same entry')
    let notWorkspace = false
    try { await registry.add(dir) } catch { notWorkspace = true }
    assert(notWorkspace)
  })
})

test('registry delete removes the workspace and only its own plugin roots in area folders', async () => {
  await withRegistry(async ({ dir, registry, settings }) => {
    await mkdir(join(dir, 'media'))
    settings.images = join(dir, 'media', 'images')
    settings.videos = join(dir, 'media', 'videos')
    const entry = await registry.create({ name: 'Doomed' })
    const other = await registry.create({ name: 'Other' })
    await mkdir(join(entry.paths.images!, 'scratch', 's1'), { recursive: true })
    await writeFile(join(entry.paths.images!, 'scratch', 's1', 'a.png'), 'x')
    await mkdir(join(entry.paths.videos!, 'film'), { recursive: true })
    await mkdir(join(entry.paths.videos!, STORE_META), { recursive: true })
    await writeFile(join(entry.paths.videos!, STORE_META, 'revision'), '3\n')
    await mkdir(join(entry.paths.images!, 'keep-me'), { recursive: true })
    await mkdir(join(other.paths.images!, 'scratch'), { recursive: true })
    await registry.delete(entry.id)
    assert(await stat(entry.paths.folder).then(() => false, () => true), 'workspace folder removed')
    assert(await stat(join(entry.paths.images!, 'scratch')).then(() => false, () => true), 'its image root removed')
    assert(await stat(join(entry.paths.images!, 'keep-me')).then(() => true, () => false), 'foreign content in the area stays, so does the area')
    assert(await stat(entry.paths.videos!).then(() => false, () => true), 'an emptied area folder goes')
    assert(await stat(settings.images).then(() => true, () => false) && await stat(join(other.paths.images!, 'scratch')).then(() => true, () => false), 'shared parent and other workspaces untouched')
    assert((await readdir(join(dir, 'root', 'workspaces'))).join() === 'other')
    assert((await registry.list()).map((item) => item.id).join() === other.id)
    let guarded = false
    await writeFile(join(dir, 'root', WORKSPACE_FILE), JSON.stringify({ version: 1, name: 'Root' }))
    const risky = await registry.add(join(dir, 'root'))
    try { await registry.delete(risky.id) } catch { guarded = true }
    assert(guarded && await stat(join(dir, 'root', 'global')).then(() => true, () => false), 'a folder that holds the storage root is never deleted')
  })
})
