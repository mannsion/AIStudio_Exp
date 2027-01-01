import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm, stat } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES } from '../support/settings.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { uuidv7 } from '../../src/lib/ids.ts'
import { createDetailStore } from '../../src/plugins/image-edit/server/detail/detail-store.ts'
import type { DetailWork } from '../../src/plugins/image-edit/server/context.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

async function rejects(operation: () => unknown | Promise<unknown>, match?: string) {
  try { await operation() } catch (error) {
    if (match) assert(error instanceof Error && error.message.includes(match), String(error))
    return error
  }
  throw new Error('Expected operation to reject')
}

async function withStore(run: (store: ReturnType<typeof createDetailStore>, root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-detail-test-'))
  try { await run(createDetailStore(createDiskFileStore(root), async () => TEST_POLICIES), root) } finally { await rm(root, { recursive: true, force: true }) }
}

/** A small solid-colour PNG. */
const png = (width = 4, height = 3, shade = 128) => encodePng({ width, height, channels: 3, data: new Uint8Array(width * height * 3).fill(shade) })
const file = (name: string) => ({ by: 'file' as const, filename: name })
const exists = (path: string) => stat(path).then(() => true, () => false)
const edit = (from: string, over: Partial<DetailWork> = {}): DetailWork & { id: string } =>
  ({ id: uuidv7(), from, request: { operation: 'edit', instruction: 'Make it night.' }, label: '', used: [], batch: null, by: 'agent', ...over })

/** A version queued from `from` and finished, as a run would leave it. */
async function made(store: ReturnType<typeof createDetailStore>, sessionId: string, from: string, over: Partial<DetailWork> = {}) {
  const [version] = await store.addVersions(sessionId, [edit(from, over)])
  await store.startVersion(sessionId, version.id, { workflow: 'qwen-image-edit', parameters: {} })
  await store.completeVersionSaved(sessionId, version.id, png(4, 3, 200), {})
  return version.id
}

test('a session takes a main picture and named references, and lists newest first', () => withStore(async (store) => {
  const first = await store.createSession({ name: 'Hat test' })
  const second = await store.createSession({ name: 'Car test' })
  assert((await store.sessions()).map((item) => item.id).join() === [second.id, first.id].join(), 'newest first')
  assert((await store.session(first.id))?.main === null)

  const main = await store.importImage(first.id, { png: png(6, 4), name: 'man.png', origin: file('man.png'), role: 'main' })
  assert(main.versionId && main.session.main === main.versionId && main.session.original === main.versionId && main.session.versions[0].operation === 'original')
  assert((await store.readImage(first.id, main.versionId))?.byteLength === main.session.versions[0].image?.bytes)

  const hat = await store.importImage(first.id, { png: png(), name: 'Red hat (final).png', origin: file('hat.png'), role: 'reference' })
  assert(hat.session.references[0].name === 'red-hat-final', 'the name is its first three words, lowercase and word-safe, without the file extension')
  const car = await store.importImage(first.id, { png: png(), name: 'car.png', origin: file('car.png'), role: 'reference', referenceName: 'car', note: 'a blue car' })
  assert(car.session.references.map((item) => item.name).join() === 'red-hat-final,car' && car.session.references[1].note === 'a blue car')
  const again = await store.importImage(first.id, { png: png(), name: 'car.png', origin: file('car.png'), role: 'reference' })
  assert(again.session.references[2].name === 'car-2', 'a made name is unique')
  await rejects(() => store.importImage(first.id, { png: png(), name: 'x', origin: file('x'), role: 'reference', referenceName: 'CAR' }), 'exists')
  await rejects(() => store.importImage(first.id, { png: png(), name: 'x', origin: file('x'), role: 'reference', referenceName: 'a b' }), 'not a usable name')
  await rejects(() => store.importImage(first.id, { png: new Uint8Array(100), name: 'bad.png', origin: file('bad'), role: 'main' }), 'PNG')

  const renamed = await store.renameReference(first.id, hat.referenceId!, 'hat')
  assert(renamed.references[0].name === 'hat')
  await rejects(() => store.renameReference(first.id, hat.referenceId!, 'car'), 'exists')
  assert((await store.setReferenceNote(first.id, hat.referenceId!, 'a red hat')).references[0].note === 'a red hat')
  assert((await store.readReferenceImage(first.id, hat.referenceId!)) !== null)
  assert((await store.thumbnail(first.id, 'reference', hat.referenceId!, 64)) !== null)
  const removed = await store.removeReference(first.id, hat.referenceId!)
  assert(removed.references.length === 2 && await store.readReferenceImage(first.id, hat.referenceId!) === null, 'the reference and its picture are gone')
  assert((await store.sessions()).find((item) => item.id === first.id)?.references === 2)
}))

test('a finished edit of the main picture becomes main; undo goes back to its parent', () => withStore(async (store) => {
  const session = await store.createSession({ name: 'Undo' })
  const { versionId: original } = await store.importImage(session.id, { png: png(), name: 'a.png', origin: file('a.png'), role: 'main' })
  const night = await made(store, session.id, original!)
  let current = (await store.session(session.id))!
  assert(current.main === night && current.versions.find((item) => item.id === night)?.parentId === original, 'the result is main')
  const hat = await made(store, session.id, night)
  assert((await store.session(session.id))!.main === hat)
  assert((await store.undoMain(session.id)).main === night)
  assert((await store.undoMain(session.id)).main === original)
  await rejects(() => store.undoMain(session.id), 'nothing to undo')
  assert((await store.makeMain(session.id, hat)).main === hat, 'make main moves it anywhere')
  // an edit of a version that is not main does not take the main picture away
  const side = await made(store, session.id, original!)
  current = (await store.session(session.id))!
  assert(current.main === hat && current.versions.some((item) => item.id === side))
}))

test('variations leave the main picture alone for the user to pick from', () => withStore(async (store) => {
  const session = await store.createSession({ name: 'Variations' })
  const { versionId: original } = await store.importImage(session.id, { png: png(), name: 'a.png', origin: file('a.png'), role: 'main' })
  const batch = uuidv7()
  const versions = await store.addVersions(session.id, [edit(original!, { batch }), edit(original!, { batch }), edit(original!, { batch })])
  for (const version of versions) {
    await store.startVersion(session.id, version.id, { workflow: 'qwen-image-edit', parameters: {} })
    await store.completeVersionSaved(session.id, version.id, png(4, 3, 90), {})
  }
  const after = (await store.session(session.id))!
  assert(after.main === original && after.versions.filter((item) => item.batch === batch && item.status === 'complete').length === 3)
  assert((await store.makeMain(session.id, versions[1].id)).main === versions[1].id)
}))

test('discard moves children up, never removes the original, and moves a discarded main back up the lineage', () => withStore(async (store, root) => {
  const session = await store.createSession({ name: 'Discard' })
  const { versionId: original } = await store.importImage(session.id, { png: png(), name: 'a.png', origin: file('a.png'), role: 'main' })
  const a = await made(store, session.id, original!)
  const b = await made(store, session.id, a)
  const c = await made(store, session.id, b)
  await rejects(() => store.discard(session.id, [original!]), 'original')
  let current = await store.discard(session.id, [b])
  assert(current.versions.find((item) => item.id === c)?.parentId === a, 'the child of a discarded version moves up')
  assert(!(await exists(`${root}/edit/detail/${session.id}/versions/${b}.png`)) && await store.readImage(session.id, b) === null, 'its picture is gone')
  assert(current.main === c)
  current = await store.discard(session.id, [c, a])
  assert(current.main === original && current.versions.length === 1, `main falls back up the lineage: ${current.main}`)
  const queued = (await store.addVersions(session.id, [edit(original!)]))[0]
  await rejects(() => store.discard(session.id, [queued.id]), 'Stop that work')
  assert((await store.pending(session.id)).map((item) => item.id).join() === queued.id)
}))

test('a picture imported as main into a session that has one is a new parentless version; the original stays', () => withStore(async (store) => {
  const session = await store.createSession({ name: 'Second main' })
  const first = await store.importImage(session.id, { png: png(), name: 'a.png', origin: file('a.png'), role: 'main' })
  const second = await store.importImage(session.id, { png: png(5, 5), name: 'b.png', origin: file('b.png'), role: 'main' })
  assert(second.session.main === second.versionId && second.session.original === first.versionId && second.session.versions.length === 2)
  assert(second.session.versions[1].parentId === null && second.session.versions[1].operation === 'original')
  await rejects(() => store.undoMain(session.id), 'nothing to undo')
  assert((await store.addReferenceFromVersion(session.id, first.versionId!, 'before')).references[0].origin.by === 'version')
}))

test('a deleted session takes its folder with it', () => withStore(async (store, root) => {
  const session = await store.createSession({ name: 'Gone' })
  await store.importImage(session.id, { png: png(), name: 'a.png', origin: file('a.png'), role: 'main' })
  await store.deleteSession(session.id)
  assert(await store.session(session.id) === null && !(await exists(`${root}/edit/detail/${session.id}`)))
}))
