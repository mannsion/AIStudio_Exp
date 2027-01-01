import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES } from '../support/settings.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { createImportStore, importPictureAdapter } from '../../src/plugins/image-edit/server/import/store.ts'
import { createImportJobs } from '../../src/plugins/image-edit/server/import/queue.ts'
import { encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { readExif, exifDate } from '../../src/plugins/image-edit/client/import/exif.ts'
import { filterImports, importFolders } from '../../src/plugins/image-edit/domain/import.ts'
import type { JudgeRecord } from '../../src/lib/pictures/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const png = (width = 4, height = 3, shade = 128) => encodePng({ width, height, channels: 3, data: new Uint8Array(width * height * 3).fill(shade) })
const sha = (n: number) => n.toString(16).padStart(64, '0')
const upload = (n: number, over: Record<string, unknown> = {}) =>
  ({ name: `p${n}.jpg`, folder: 'Trip/Beach', format: 'jpeg', bytes: 1000, sha256: sha(n), width: 40, height: 30, taken: null, camera: null, ...over })

async function withStore(run: (store: ReturnType<typeof createImportStore>, root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-import-test-'))
  const store = createImportStore(createDiskFileStore(root), async () => TEST_POLICIES, { flushMs: 0 })
  try { await run(store, root) } finally { await rm(root, { recursive: true, force: true }) }
}

test('add saves a pending picture with imported origin and lists newest first', () => withStore(async (store) => {
  const a = await store.add(png(4, 3), upload(1))
  const b = await store.add(png(6, 2), upload(2, { taken: '2024-05-17T14:03:09', camera: 'Canon X' }))
  assert(a.status === 'added' && a.picture.status === 'pending' && a.picture.width === 4 && a.picture.format === 'jpeg')
  assert((await store.list()).map((item) => item.id).join() === [b.picture.id, a.picture.id].join())
  const record = (await store.get(b.picture.id))!
  assert(record.picture.origin.by === 'imported' && record.picture.origin.camera === 'Canon X' && record.picture.origin.width === 40 && record.picture.origin.sha256 === sha(2))
  assert((await store.readImage(a.picture.id))?.byteLength === (await store.get(a.picture.id))!.bytes)
}))

test('add refuses bad PNGs and oversize pictures, and skips duplicates by SHA-256', () => withStore(async (store) => {
  let failed = false
  try { await store.add(new Uint8Array(50), upload(1)) } catch { failed = true }
  assert(failed, 'not a PNG')
  const wide = TEST_POLICIES.import.maxEdge + 1
  failed = false
  try { await store.add(png(wide, 1), upload(1)) } catch (error) { failed = String(error).includes('longer') }
  assert(failed, 'over the edge limit')
  const first = await store.add(png(), upload(7))
  const again = await store.add(png(8, 8), upload(7, { name: 'copy.jpg' }))
  assert(again.status === 'duplicate' && again.picture.id === first.picture.id && again.picture.name === 'p7.jpg')
  assert((await store.list()).length === 1)
}))

test('status, patch (origin untouched), retry and remove', () => withStore(async (store, root) => {
  const { picture } = await store.add(png(), upload(3))
  assert(await store.patch(picture.id, { judge: { state: 'unavailable', at: 1, reason: 'none' } }))
  const origin = (await store.get(picture.id))!.picture.origin
  assert(await store.patch(picture.id, { origin: { by: 'generated' } }))
  assert((await store.get(picture.id))!.picture.origin.by === 'imported' && (await store.get(picture.id))!.picture.judge?.state === 'unavailable' && origin.by === 'imported')
  assert(!await store.patch(crypto.randomUUID(), {}))
  await store.setStatus(picture.id, 'failed', 'boom')
  assert((await store.list())[0].status === 'failed' && (await store.list())[0].error === 'boom')
  assert((await store.retry([picture.id])).length === 1 && (await store.list())[0].status === 'pending')
  assert(await store.remove([picture.id]) === 1 && (await store.list()).length === 0)
  assert(!(await stat(`${root}/import/${picture.id}`).then(() => true, () => false)))
}))

test('the catalog file and the record are written', () => withStore(async (store, root) => {
  const { picture } = await store.add(png(), upload(4))
  await store.flush()
  const index = JSON.parse(await readFile(`${root}/import/index.json`, 'utf8'))
  assert(index.pictures.length === 1 && index.pictures[0].id === picture.id)
  assert((await readFile(`${root}/import/${picture.id}/import.json`, 'utf8')).includes('"status": "pending"'))
}))

test('the adapter answers metadata and updates through the store', async () => {
  assert(importPictureAdapter.refOf('import/abc/picture.png') === null)
  const id = crypto.randomUUID()
  assert(importPictureAdapter.refOf(`import/${id}/picture.png`)?.ref === id && importPictureAdapter.refOf(`import/${id}/other.png`) === null)
  assert(importPictureAdapter.pathOf({ source: 'import', ref: id }) === `import/${id}/picture.png` && importPictureAdapter.pathOf({ source: 'scratch-image', ref: id }) === null)
})

const judged: JudgeRecord = { state: 'ready', at: 1, model: 'm', caption: 'A beach.', tags: ['beach'], subjects: [], style: 'photo', quality: { score: 8, problems: [] }, text: null, nsfw: false }

function fakeJobs(store: ReturnType<typeof createImportStore>, options: { judge?: () => Promise<JudgeRecord>; vision?: () => Promise<void> } = {}) {
  const events: string[] = []
  const jobs = createImportJobs({
    store, workspaceId: () => 'ws', policies: async () => TEST_POLICIES,
    vision: async (items) => { await options.vision?.(); const id = items[0].path.split('/')[1]; await store.patch(id, { vision: { version: 1, state: 'unavailable', at: 1, reason: 'off' } as never }) },
    judge: async () => options.judge ? await options.judge() : judged,
    patch: async (_store, ref, patch) => store.patch(ref.ref, patch),
    announce: (_ws, key) => { events.push(key) },
    now: () => 1,
  })
  return { jobs, events }
}

test('the queue runs vision and the judge, then marks the picture imported', () => withStore(async (store) => {
  const { jobs, events } = fakeJobs(store)
  const a = await store.add(png(), upload(10))
  const b = await store.add(png(), upload(11))
  await jobs.enqueue([a.picture.id, b.picture.id])
  const state = await jobs.idle(5000)
  assert(state.waiting === 0 && state.running === 0)
  const list = await store.list()
  assert(list.every((item) => item.status === 'imported' && item.quality === 8 && item.vision === 'unavailable' && item.tags[0] === 'beach'))
  assert(events.length >= 2)
}))

test('a failed judge still imports; a missing file fails with Retry', () => withStore(async (store, root) => {
  const { jobs } = fakeJobs(store, { judge: () => Promise.reject(new Error('no model')) })
  const a = await store.add(png(), upload(20))
  const b = await store.add(png(), upload(21))
  await rm(`${root}/import/${b.picture.id}/picture.png`, { force: true })
  await jobs.enqueue([a.picture.id, b.picture.id])
  await jobs.idle(5000)
  const byId = new Map((await store.list()).map((item) => [item.id, item]))
  assert(byId.get(a.picture.id)!.status === 'imported' && byId.get(a.picture.id)!.judge === 'failed')
  assert(byId.get(b.picture.id)!.status === 'failed' && byId.get(b.picture.id)!.error)
  await writeFile(`${root}/import/${b.picture.id}/picture.png`, png())
  await jobs.retry([b.picture.id])
  await jobs.idle(5000)
  assert((await store.list()).every((item) => item.status === 'imported'))
}))

test('cancel stops running work as failed; resume picks up pending pictures', () => withStore(async (store) => {
  let release!: () => void
  const gate = new Promise<void>((resolve) => { release = resolve })
  const { jobs } = fakeJobs(store, { judge: async () => { await gate; return judged } })
  const a = await store.add(png(), upload(30))
  await jobs.enqueue([a.picture.id])
  await new Promise((resolve) => setTimeout(resolve, 20))
  assert(await jobs.cancel() >= 1)
  release()
  await jobs.idle(5000)
  const stopped = (await store.list())[0]
  assert(stopped.status === 'failed' && stopped.error === 'Stopped.')
  await store.retry([a.picture.id])
  await jobs.resume()
  await jobs.idle(5000)
  assert((await store.list())[0].status === 'imported')
}))

test('EXIF: date and camera from a JPEG; nothing from other bytes', () => {
  assert(exifDate('2024:05:17 14:03:09') === '2024-05-17T14:03:09' && exifDate('0000:00:00 00:00:00') === null)
  const text = (value: string) => [...new TextEncoder().encode(`${value}\0`)]
  const make = text('Canon'), model = text('Canon EOS R5'), date = text('2024:05:17 14:03:09')
  // big-endian TIFF: IFD0 at 8 with Make, Model, ExifIFD pointer; ExifIFD with DateTimeOriginal
  const tiff: number[] = [0x4d, 0x4d, 0, 42, 0, 0, 0, 8]
  const entry = (tag: number, count: number, value: number) => [tag >> 8, tag & 255, 0, 2, 0, 0, count >> 8 & 255 ? 0 : 0, count, ...[value >> 24 & 255, value >> 16 & 255, value >> 8 & 255, value & 255]]
  const ifd0 = 8, ifd0Size = 2 + 3 * 12 + 4
  const exifAt = ifd0 + ifd0Size
  const exifSize = 2 + 12 + 4
  const makeAt = exifAt + exifSize, modelAt = makeAt + make.length, dateAt = modelAt + model.length
  const long = (tag: number, value: number) => [tag >> 8, tag & 255, 0, 4, 0, 0, 0, 1, value >> 24 & 255, value >> 16 & 255, value >> 8 & 255, value & 255]
  tiff.push(0, 3, ...entry(0x010f, make.length, makeAt), ...entry(0x0110, model.length, modelAt), ...long(0x8769, exifAt), 0, 0, 0, 0)
  tiff.push(0, 1, ...entry(0x9003, date.length, dateAt), 0, 0, 0, 0, ...make, ...model, ...date)
  const body = [...new TextEncoder().encode('Exif\0\0'), ...tiff]
  const jpeg = Uint8Array.from([0xff, 0xd8, 0xff, 0xe1, (body.length + 2) >> 8, (body.length + 2) & 255, ...body, 0xff, 0xd9])
  const facts = readExif(jpeg)
  assert(facts.taken === '2024-05-17T14:03:09' && facts.camera === 'Canon EOS R5', JSON.stringify(facts))
  assert(readExif(new Uint8Array([1, 2, 3])).taken === null)
})

test('filters and folders', () => {
  const item = (id: string, folder: string, name: string, status: 'pending' | 'imported' = 'imported') => ({
    id, name, folder, status, error: null, width: 1, height: 1, bytes: 1, format: 'png', sha256: id, createdAt: 1, updatedAt: 1,
    vision: null, judge: null, quality: null, caption: name === 'dog.jpg' ? 'A dog on sand' : '', tags: [], nsfw: false,
  })
  const list = [item('1', 'Trip/Beach', 'dog.jpg'), item('2', 'Trip', 'cat.jpg', 'pending'), item('3', '', 'x.png')]
  assert(importFolders(list).map((entry) => `${entry.folder}:${entry.count}`).join() === 'Trip:2,Trip/Beach:1')
  assert(filterImports(list, { status: 'all', folder: 'Trip', query: '' }).length === 2)
  assert(filterImports(list, { status: 'imported', folder: null, query: 'sand' }).length === 1)
})
