import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm, stat } from 'node:fs/promises'
import { test } from 'bun:test'
import { uuidv7 } from '../../src/lib/ids.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { createScriptsStore, ScriptsConflictError, type ScriptsStore } from '../../src/plugins/video/scripts/server/store.ts'
import { itemFile, itemSideFile } from '../../src/plugins/video/scripts/contracts/storage.ts'
import type { ScriptsSession } from '../../src/plugins/video/scripts/contracts/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
async function rejects(operation: () => unknown | Promise<unknown>, match: string) {
  try { await operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error(`Expected operation to reject: ${match}`)
}

const exists = (path: string) => stat(path).then(() => true, () => false)
const MEDIA = { type: 'image' as const, ext: 'png', contentType: 'image/png', width: 4, height: 3 }

/** A minimal session: the store keeps whatever the domain gives it, so only the fields it reads are filled. */
const session = (name: string, now: number): ScriptsSession => ({
  id: uuidv7(now), name, revision: 1, story: { logline: '', premise: '', style: '' }, entities: [], scenes: [], shots: [],
  settings: { imageEngine: 'qwen-image', imageModel: null, preset: 'draft', canvas: { width: 1344, height: 768 }, waitForApproval: true },
  drive: null, overrides: null, createdAt: now, updatedAt: now,
})

async function withStore(run: (store: ScriptsStore, root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-scripts-test-'))
  try { await run(createScriptsStore(createDiskFileStore(root)), root) } finally { await rm(root, { recursive: true, force: true }) }
}

test('scripts are created, listed, changed with a revision, and deleted with their folder', () => withStore(async (store, root) => {
  const created = await store.create(session('First', 1))
  const listed = await store.sessions()
  assert(listed.length === 1 && listed[0]!.name === 'First' && listed[0]!.scenes === 0 && listed[0]!.shots === 0 && listed[0]!.poster === null)
  const renamed = await store.update(created.id, (current) => ({ ...current, name: 'Second' }), 1)
  assert(renamed.name === 'Second' && renamed.revision === 2 && (await store.session(created.id))!.name === 'Second')
  await rejects(() => store.update(created.id, (current) => current, 1), 'changed while')
  try { await store.update(created.id, (current) => current, 1) } catch (error) { assert(error instanceof ScriptsConflictError && error.expected === 1 && error.actual === 2) }
  assert((await store.update(created.id, (current) => current)).revision === 2)
  await rejects(() => store.create(created), 'exists already')
  await store.remove(created.id)
  assert(await store.session(created.id) === null && !await exists(`${root}/video/scripts/${created.id}`))
  await rejects(() => store.update(created.id, (current) => current), 'no longer exists')
}))

test('ids and side names are checked before they become paths', () => withStore(async (store) => {
  const made = await store.create(session('S', 1))
  await rejects(() => store.session('../x'), 'Invalid session id')
  await rejects(() => store.item(made.id, '../../etc/passwd'), 'Invalid item id')
  await rejects(() => store.createItem(made.id, { id: 'a/b', kind: 'drawing', label: 'x' }), 'Invalid item id')
  const item = await store.createItem(made.id, { kind: 'drawing', label: 'x' })
  await rejects(() => store.saveItemSide(made.id, item.id, 0, 'evil.txt' as never, new Uint8Array(1)), 'Invalid file name')
  await rejects(() => store.readItemSide(made.id, item.id, -1, 'poster.jpg'), 'Invalid revision')
  await rejects(() => store.saveItemMedia(made.id, item.id, new Uint8Array(1), { ...MEDIA, ext: '../png' }), 'Invalid media type')
}))

test('an item is queued with defaults, made ready with its media, run again as a new revision, and removed', () => withStore(async (store, root) => {
  const made = await store.create(session('S', 1))
  const queued = await store.createItem(made.id, { kind: 'take', label: '  Shot 1  ' })
  assert(queued.state === 'queued' && queued.rev === 0 && queued.error === null && queued.media === null && queued.recipe === null && queued.key === null)
  assert(queued.label === 'Shot 1' && queued.inputs.length === 0 && queued.for.shot === null)
  await rejects(() => store.createItem(uuidv7(), { kind: 'take', label: 'x' }), 'no longer exists')

  const bytes = new Uint8Array([0x89, 1, 2, 3, 4])
  const ready = await store.saveItemMedia(made.id, queued.id, bytes, MEDIA)
  assert(ready.state === 'ready' && ready.rev === 0 && ready.media?.bytes === 5 && ready.media.ext === 'png')
  assert(await exists(`${root}/${itemFile(made.id, queued.id, 0, 'png')}`))
  assert((await store.readItemMedia(made.id, queued.id))![0] === 0x89)
  const ranged = await store.open(itemFile(made.id, queued.id, 0, 'png'), { start: 1, end: 3 })
  assert(ranged && new Uint8Array(await new Response(ranged).arrayBuffer()).join() === '1,2,3')
  assert((await store.stat(itemFile(made.id, queued.id, 0, 'png')))?.size === 5 && await store.stat('video/scripts/none') === null)

  // a new revision keeps the old file beside it
  const again = await store.saveItemMedia(made.id, queued.id, new Uint8Array([9, 9]), MEDIA, { newRev: true })
  assert(again.rev === 1 && again.media?.bytes === 2)
  assert((await store.readItemMedia(made.id, queued.id, 0))!.byteLength === 5 && (await store.readItemMedia(made.id, queued.id))!.byteLength === 2)

  await store.saveItemSide(made.id, queued.id, 1, 'poster.jpg', new Uint8Array([7]))
  assert((await store.readItemSide(made.id, queued.id, 1, 'poster.jpg'))![0] === 7 && await store.readItemSide(made.id, queued.id, 0, 'poster.jpg') === null)
  assert(await exists(`${root}/${itemSideFile(made.id, queued.id, 1, 'poster.jpg')}`))

  const updated = await store.updateItem(made.id, queued.id, (item) => ({ ...item, label: 'Renamed' }))
  assert(updated.label === 'Renamed' && (await store.item(made.id, queued.id))!.label === 'Renamed')
  assert((await store.updateItem(made.id, queued.id, (item) => item)) !== undefined)

  // the index lists items newest first and follows every change
  await new Promise((resolve) => setTimeout(resolve, 3))
  const second = await store.createItem(made.id, { kind: 'drawing', label: 'Drawing' })
  assert((await store.items(made.id)).map((item) => item.id).join() === `${second.id},${queued.id}`)
  assert((await store.items(made.id)).find((item) => item.id === queued.id)!.label === 'Renamed')
  await store.removeItem(made.id, queued.id)
  assert((await store.items(made.id)).map((item) => item.id).join() === second.id && await store.item(made.id, queued.id) === null)
  assert(!await exists(`${root}/video/scripts/${made.id}/pool/${queued.id}`))
}))

test('the index is rebuilt from the item folders when it is missing, and the summary poster is the newest chosen take', () => withStore(async (store, root) => {
  const made = await store.create(session('S', 1))
  const drawing = await store.createItem(made.id, { kind: 'drawing', label: 'D' })
  await store.saveItemMedia(made.id, drawing.id, new Uint8Array([1]), MEDIA)
  await new Promise((resolve) => setTimeout(resolve, 3))
  const take = await store.createItem(made.id, { kind: 'take', label: 'T' })
  await store.saveItemMedia(made.id, take.id, new Uint8Array([1, 2]), { type: 'video', ext: 'mp4', contentType: 'video/mp4' })
  assert((await store.sessions())[0]!.poster?.item === drawing.id)
  await store.update(made.id, (current) => ({ ...current, shots: [{ id: uuidv7(), chosenTake: take.id } as never] }))
  assert((await store.sessions())[0]!.poster?.item === take.id)

  await rm(`${root}/video/scripts/${made.id}/pool/index.json`, { force: true })
  assert((await store.items(made.id)).map((item) => item.id).join() === `${take.id},${drawing.id}`)
  assert(await exists(`${root}/video/scripts/${made.id}/pool/index.json`))

  await store.appendJournal(made.id, { at: 1, by: 'user', turn: null, area: null, action: 'test', target: null, args: {}, result: null })
  assert((await readFile(`${root}/video/scripts/${made.id}/journal.jsonl`, 'utf8')).includes('"test"'))
}))
