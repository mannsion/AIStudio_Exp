import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { createDiskFileStore } from '../../../src/server/storage/file-store.ts'
import { createScratchStore, ScratchConflictError } from '../../../src/plugins/video/scratch/server/store.ts'
import { newSession } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { applyChange } from '../../../src/plugins/video/scratch/domain/changes.ts'
import { emptyParts } from '../../../src/plugins/video/scratch/domain/defaults.ts'
import { h3Clip } from '../../../src/lib/video/h3.ts'
import { uuidv7 } from '../../../src/lib/ids.ts'
import { encodePng } from '../../../src/server/image-runs/thumbnail.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
async function rejects(operation: () => unknown | Promise<unknown>, match: string) {
  try { await operation() } catch (error) {
    assert(error instanceof Error && error.message.includes(match), String(error))
    return
  }
  throw new Error('Expected operation to reject')
}

async function withStore(run: (store: ReturnType<typeof createScratchStore>, root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-video-test-'))
  try { await run(createScratchStore(createDiskFileStore(root)), root) } finally { await rm(root, { recursive: true, force: true }) }
}
const png = (width = 4, height = 3) => encodePng({ width, height, channels: 3, data: new Uint8Array(width * height * 3).fill(100) })
const exists = (path: string) => stat(path).then(() => true, () => false)

test('sessions are created, listed, changed with a revision and deleted', () => withStore(async (store, root) => {
  const created = await store.create(newSession({ id: uuidv7(), name: 'First', mode: 'quality', now: 1 }))
  assert((await store.sessions()).map((item) => item.id).join() === created.id)
  const renamed = await store.update(created.id, (session) => applyChange(session, { kind: 'name', name: 'Second' }), 1)
  assert(renamed.name === 'Second' && renamed.revision === 2)
  await rejects(() => store.update(created.id, (session) => session, 1), 'changed while')
  try { await store.update(created.id, (session) => session, 1) } catch (error) { assert(error instanceof ScratchConflictError && error.actual === 2) }
  // a change that changes nothing writes nothing
  assert((await store.update(created.id, (session) => session)).revision === 2)
  await store.remove(created.id)
  assert((await store.sessions()).length === 0 && !await exists(`${root}/video/scratch/${created.id}`))
}))

test('media: a running record becomes ready with its file and thumbnail, and is removed with its folder', () => withStore(async (store, root) => {
  const session = await store.create(newSession({ id: uuidv7(), name: 'S', mode: 'quality', now: 1 }))
  const running = await store.createMedia(session.id, { kind: 'picture', label: 'June', origin: { by: 'upload', filename: 'june.png' } })
  assert(running.state === 'running' && (await store.media(session.id)).length === 1)
  const ready = await store.saveMediaFile(session.id, running.id, png(), { ext: 'png', type: 'image/png', width: 4, height: 3, seconds: null, audio: null })
  assert(ready.state === 'ready' && ready.file!.bytes > 0)
  await store.saveMediaThumb(session.id, running.id, new Uint8Array([0xff, 0xd8, 0xff]))
  assert(await exists(`${root}/video/scratch/${session.id}/media/${running.id}/thumb.jpg`))
  const read = await store.readMediaFile(session.id, running.id)
  assert(read && read.bytes.byteLength === ready.file!.bytes)
  const failed = await store.patchMedia(session.id, running.id, { state: 'failed', error: 'no' })
  assert(failed.error === 'no')
  await store.removeMedia(session.id, running.id)
  assert((await store.media(session.id)).length === 0)
}))

test('takes are numbered, patched, keep their files and leave the stage when removed', () => withStore(async (store, root) => {
  const session = await store.create(newSession({ id: uuidv7(), name: 'S', mode: 'quality', now: 1 }))
  const input = (id: string) => ({
    id, clip: { ...h3Clip('frames', 5, { width: 1344, height: 768 }), ...emptyParts() }, words: session.draft.words, prompt: 'p', frames: 124,
    tuning: { mode: 'quality', quality: 'final' as const, steps: null, sampler: null, scheduler: null, shift: null, attention: null, sparse: null, refDetail: 'match' as const, loras: [], seed: 1, checkpoint: null },
  })
  const a = await store.createTake(session.id, input(uuidv7()))
  const b = await store.createTake(session.id, input(uuidv7()))
  assert(a.number === 1 && b.number === 2 && a.state === 'queued')
  assert((await store.takes(session.id)).map((take) => take.number).join() === '2,1', 'newest first')
  await store.patchTake(session.id, a.id, { state: 'failed', error: 'boom' })
  assert((await store.take(session.id, a.id))!.error === 'boom')
  const clip = new Uint8Array(1000).fill(7)
  assert(await store.saveTakeClip(session.id, a.id, clip) === 1000)
  assert((await store.readTakeFile(session.id, a.id, 'clip'))!.byteLength === 1000)
  const ranged = await store.open(`video/scratch/${session.id}/takes/${a.id}/clip.mp4`, { start: 10, end: 19 })
  assert(ranged && (await new Response(ranged).arrayBuffer()).byteLength === 10)
  await store.saveTakeFile(session.id, a.id, 'poster', new Uint8Array([1, 2, 3]))
  assert((await store.take(session.id, a.id))!.files.poster)
  await store.update(session.id, (current) => applyChange(current, { kind: 'select', takeId: a.id }))
  await store.removeTake(session.id, a.id)
  assert((await store.session(session.id))!.selectedTakeId === null && !await exists(`${root}/video/scratch/${session.id}/takes/${a.id}`))
  const view = await store.view(session.id)
  assert(view && view.takes.length === 1 && view.media.length === 0)
}))

test('a session saved before checkpoints and music read with their starting values, and nothing else is rewritten', () => withStore(async (store, root) => {
  const created = await store.create(newSession({ id: uuidv7(), name: 'Old', mode: 'turbo', now: 1 }))
  const path = `${root}/video/scratch/${created.id}/session.json`
  const saved = JSON.parse(await readFile(path, 'utf8'))
  delete saved.music
  delete saved.video.checkpoints
  saved.video.steps = 12
  await writeFile(path, JSON.stringify(saved), 'utf8')
  const read = (await store.session(created.id))!
  assert(read.music.model === null && read.music.steps === null && read.music.cfg === null, JSON.stringify(read.music))
  assert(read.video.checkpoints.frames === null && read.video.checkpoints.references === null && read.video.steps === 12 && read.video.mode === 'turbo' && read.name === 'Old')
  // half a record (only one task) keeps what it has
  saved.video.checkpoints = { frames: 'c/a.safetensors' }
  saved.music = { model: 'm.safetensors' }
  await writeFile(path, JSON.stringify(saved), 'utf8')
  const half = (await store.session(created.id))!
  assert(half.video.checkpoints.frames === 'c/a.safetensors' && half.video.checkpoints.references === null && half.music.model === 'm.safetensors' && half.music.cfg === null, JSON.stringify([half.video.checkpoints, half.music]))
  // a change on an old session writes the new fields
  const updated = await store.update(created.id, (session) => applyChange(session, { kind: 'music', music: { steps: 30 } }))
  assert(JSON.parse(await readFile(path, 'utf8')).music.steps === 30 && updated.music.steps === 30)
}))
