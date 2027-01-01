import { tmpdir } from 'node:os'
import { mkdtemp, rm, stat, writeFile } from 'node:fs/promises'
import { test } from 'bun:test'
import { join } from 'node:path'
import { TEST_POLICIES } from '../support/settings.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { createEditStore } from '../../src/plugins/image-edit/server/edit-store.ts'
import { filterStacks, summarize } from '../../src/plugins/image-edit/domain/stacks.ts'
import { encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { uuidv7 } from '../../src/lib/ids.ts'
import type { EditWork } from '../../src/plugins/image-edit/contracts/types.ts'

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

async function withStore(run: (store: ReturnType<typeof createEditStore>, root: string) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-edit-test-'))
  try { await run(createEditStore(createDiskFileStore(root), async () => TEST_POLICIES), root) } finally { await rm(root, { recursive: true, force: true }) }
}

/** A small solid-colour PNG. */
const png = (width = 4, height = 3, shade = 128) => encodePng({ width, height, channels: 3, data: new Uint8Array(width * height * 3).fill(shade) })
const THUMB = Uint8Array.from([0xff, 0xd8, 0xff, 1, 2, 3, 4])
const file = (name: string) => ({ by: 'file' as const, filename: name })
const edit = (stackId: string, from: string, over: Partial<EditWork> = {}): EditWork & { id: string } =>
  ({ id: uuidv7(), stackId, from, request: { operation: 'edit', instruction: 'Make it night.' }, by: 'agent', ...over })
const exists = (path: string) => stat(path).then(() => true, () => false)

test('boards hold imported pictures, newest first, each with one complete original', () => withStore(async (store) => {
  const board = await store.createBoard({ name: 'Shots' })
  assert((await store.boards()).length === 1 && (await store.board(board.id))?.setup.loras.length === 0)
  const a = await store.importImage(board.id, { png: png(4, 3), name: 'a.png', origin: file('a.png') })
  const b = await store.importImage(board.id, { png: png(6, 2), name: 'b.png', origin: file('b.png') })
  assert(a.versions.length === 1 && a.original === a.pick && a.versions[0].image?.width === 4 && a.versions[0].image?.height === 3)
  const list = await store.stacks(board.id)
  assert(list.map((item) => item.id).join() === [b.id, a.id].join(), 'newest first')
  assert(list[0].face?.width === 6 && list[0].versions === 1 && list[0].origin === 'file')
  assert((await store.readImage(board.id, a.id, a.original))?.byteLength === a.versions[0].image?.bytes)
  await rejects(() => store.importImage(board.id, { png: new Uint8Array(100), name: 'bad.png', origin: file('bad') }), 'PNG')
  await rejects(() => store.importImage(board.id, { png: png(), thumb: new Uint8Array([1, 2, 3]), name: 'bad.png', origin: file('bad') }), 'JPEG')
  assert((await store.boards())[0].stacks === 2)
}))

test('queued versions run, complete and apply then: replace deletes the old original and re-parents its children', () => withStore(async (store, root) => {
  const board = await store.createBoard({ name: 'Replace' })
  const stack = await store.importImage(board.id, { png: png(), name: 'p.png', origin: file('p.png') })
  const first = stack.original
  const [one, two, three] = await store.addVersions(board.id, [edit(stack.id, first), edit(stack.id, first, { label: 'Second' }), edit(stack.id, first, { then: 'replace' })])
  assert(one.status === 'queued' && one.parentId === first && one.label === 'Make it night.' && two.label === 'Second' && three.then === 'replace')
  let summary = (await store.stacks(board.id))[0]
  assert(summary.queued === 3 && summary.versions === 1)
  await store.startVersion(board.id, stack.id, one.id, { workflow: 'qwen-image-edit', parameters: { seed: 1 } })
  await store.completeVersion(board.id, stack.id, one.id, png(8, 6), { seed: 7 })
  let current = (await store.stack(board.id, stack.id))!
  assert(current.versions.find((item) => item.id === one.id)?.parameters.seed === 7 && current.pick === first, 'then none leaves the pick')
  await store.completeVersion(board.id, stack.id, two.id, png(8, 6), {})
  await store.completeVersion(board.id, stack.id, three.id, png(16, 12), {})
  current = (await store.stack(board.id, stack.id))!
  assert(current.original === three.id && current.pick === three.id, 'the new picture is the original and the pick')
  assert(!current.versions.some((item) => item.id === first), 'the old original is gone')
  assert(current.versions.find((item) => item.id === three.id)?.parentId === null)
  assert(current.versions.find((item) => item.id === one.id)?.parentId === three.id && current.versions.find((item) => item.id === two.id)?.parentId === three.id)
  assert(!await exists(join(root, 'edit', 'boards', board.id, 'stacks', stack.id, `${first}.png`)), 'its picture file is removed too')
  assert(await store.readImage(board.id, stack.id, first) === null)
  summary = (await store.stacks(board.id))[0]
  assert(summary.versions === 3 && summary.queued === 0 && summary.face?.versionId === three.id && summary.face.width === 16)
  // while other work still starts from the original, replacing it keeps it (an original no longer) for that work
  const [four, five] = await store.addVersions(board.id, [edit(stack.id, three.id), edit(stack.id, three.id, { then: 'replace' })])
  await store.completeVersion(board.id, stack.id, five.id, png(4, 4), {})
  current = (await store.stack(board.id, stack.id))!
  assert(current.original === five.id && current.versions.some((item) => item.id === three.id), 'the old original stays while four waits on it')
  assert(current.versions.find((item) => item.id === four.id)?.status === 'queued')
}))

test('failed work can run again; a stale completion is refused', () => withStore(async (store) => {
  const board = await store.createBoard({ name: 'Retry' })
  const stack = await store.importImage(board.id, { png: png(), name: 'r.png', origin: file('r.png') })
  const [version] = await store.addVersions(board.id, [edit(stack.id, stack.original)])
  assert((await store.pending(board.id)).length === 1)
  await store.startVersion(board.id, stack.id, version.id, { workflow: 'w', parameters: {} })
  await store.failVersion(board.id, stack.id, version.id, 'failed', 'ComfyUI said no.')
  let summary = (await store.stacks(board.id))[0]
  assert(summary.failed === 1 && summary.queued === 0 && (await store.pending(board.id)).length === 0)
  await rejects(() => store.completeVersion(board.id, stack.id, version.id, png(), {}), 'no longer active')
  await store.requeueVersion(board.id, stack.id, version.id)
  summary = (await store.stacks(board.id))[0]
  assert(summary.failed === 0 && summary.queued === 1)
  await rejects(() => store.requeueVersion(board.id, stack.id, version.id), 'failed or stopped')
}))

test('pick and discard: the original is refused, children move up, a discarded pick falls back to the newest', () => withStore(async (store, root) => {
  const board = await store.createBoard({ name: 'Rules' })
  const stack = await store.importImage(board.id, { png: png(), name: 's.png', origin: file('s.png') })
  const root0 = stack.original
  const finish = async (version: { id: string }) => {
    await store.startVersion(board.id, stack.id, version.id, { workflow: 'w', parameters: {} })
    await store.completeVersion(board.id, stack.id, version.id, png(5, 5), {})
  }
  const [a] = await store.addVersions(board.id, [edit(stack.id, root0)])
  await finish(a)
  const [b] = await store.addVersions(board.id, [edit(stack.id, a.id)])
  await finish(b)
  const [c] = await store.addVersions(board.id, [edit(stack.id, root0)])
  await finish(c)
  await rejects(() => store.pick(board.id, stack.id, uuidv7()), 'no longer exists')
  await store.pick(board.id, stack.id, b.id)
  await rejects(() => store.discard(board.id, stack.id, [root0]), 'Make another version the original first')
  let next = await store.discard(board.id, stack.id, [b.id, a.id])
  assert(next.pick === c.id, 'the pick falls to the newest finished version')
  assert(!next.versions.some((item) => item.id === a.id || item.id === b.id))
  assert(!await exists(join(root, 'edit', 'boards', board.id, 'stacks', stack.id, `${a.id}.png`)))
  const [d] = await store.addVersions(board.id, [edit(stack.id, c.id)])
  await store.startVersion(board.id, stack.id, d.id, { workflow: 'w', parameters: {} })
  await store.completeVersion(board.id, stack.id, d.id, png(5, 5), {})
  next = await store.discard(board.id, stack.id, [c.id])
  assert(next.versions.find((item) => item.id === d.id)?.parentId === root0, 'children of a discarded version move to its parent')
  next = await store.makeOriginal(board.id, stack.id, d.id, false)
  assert(next.original === d.id && next.pick === d.id && next.versions.length === 2, 'making an original keeps the old one')
  const [queued] = await store.addVersions(board.id, [edit(stack.id, d.id)])
  await rejects(() => store.discard(board.id, stack.id, [queued.id]), 'Stop that work')
  await rejects(() => store.addVersions(board.id, [edit(stack.id, queued.id)]), 'no picture yet')
}))

test('a version can be split out into a stack of its own, and the limits refuse politely', () => withStore(async (store) => {
  const board = await store.createBoard({ name: 'Split' })
  const stack = await store.importImage(board.id, { png: png(), thumb: THUMB, name: 'big.png', origin: file('big.png') })
  const [version] = await store.addVersions(board.id, [edit(stack.id, stack.original, { label: 'Night' })])
  await store.startVersion(board.id, stack.id, version.id, { workflow: 'w', parameters: {} })
  await store.completeVersion(board.id, stack.id, version.id, png(9, 9), {})
  const split = await store.split(board.id, stack.id, version.id)
  assert(split.name === 'Night' && split.origin.by === 'split' && split.versions.length === 1 && split.versions[0].image?.width === 9)
  assert((await store.stack(board.id, stack.id))!.versions.length === 2, 'the version stays where it was')
  assert((await store.readImage(board.id, split.id, split.original))?.byteLength === split.versions[0].image?.bytes)
  const copy = await store.split(board.id, stack.id, stack.original)
  assert(copy.name === 'big.png' && (await store.thumbnail(board.id, copy.id, copy.original, 128))?.bytes.byteLength === THUMB.byteLength, 'the import thumbnail comes along')
  const many = Array.from({ length: TEST_POLICIES.edit.versionsMax }, () => edit(stack.id, stack.original))
  await rejects(() => store.addVersions(board.id, many), 'at most')
  assert(filterStacks(await store.stacks(board.id), 'split').length === 2)
  assert(filterStacks(await store.stacks(board.id), 'edited', 'BIG').length === 1)
  assert(filterStacks(await store.stacks(board.id), 'queued').length === 0)
}))

test('the index is rebuilt from the stacks when it is missing or damaged', () => withStore(async (store, root) => {
  const board = await store.createBoard({ name: 'Index' })
  const a = await store.importImage(board.id, { png: png(), name: 'a.png', origin: file('a.png') })
  const b = await store.importImage(board.id, { png: png(2, 2), name: 'b.png', origin: file('b.png') })
  const index = join(root, 'edit', 'boards', board.id, 'index.json')
  const before = await store.stacks(board.id)
  await rm(index, { force: true })
  const rebuilt = await store.stacks(board.id)
  assert(JSON.stringify(rebuilt) === JSON.stringify(before) && rebuilt.map((item) => item.id).join() === [b.id, a.id].join())
  assert(await exists(index), 'the rebuilt index is saved again')
  await writeFile(index, '{ not json', 'utf8')
  assert((await store.stacks(board.id)).length === 2)
  assert(JSON.stringify(summarize((await store.stack(board.id, a.id))!)) === JSON.stringify(rebuilt.find((item) => item.id === a.id)))
}))

test('thumbnails: the import thumbnail serves small edges, a made one the large ones', () => withStore(async (store) => {
  const board = await store.createBoard({ name: 'Thumbs' })
  const stack = await store.importImage(board.id, { png: png(64, 48), thumb: THUMB, name: 't.png', origin: file('t.png') })
  const small = await store.thumbnail(board.id, stack.id, stack.original, TEST_POLICIES.edit.import.thumbEdge)
  assert(small?.type === 'image/jpeg' && small.bytes.byteLength === THUMB.byteLength, 'the browser\'s own thumbnail')
  const large = await store.thumbnail(board.id, stack.id, stack.original, TEST_POLICIES.edit.import.thumbEdge + 1)
  assert(large && large.bytes.byteLength !== THUMB.byteLength && (large.type === 'image/jpeg' || large.type === 'image/png'), 'made from the picture')
  assert(await store.thumbnail(board.id, stack.id, uuidv7(), 64) === null)
}))

test('deleting stacks and boards removes their files; a captured store keeps working on the same workspace', () => withStore(async (store, root) => {
  const board = await store.createBoard({ name: 'Delete' })
  const a = await store.importImage(board.id, { png: png(), name: 'a.png', origin: file('a.png') })
  const b = await store.importImage(board.id, { png: png(), name: 'b.png', origin: file('b.png') })
  const captured = await store.capture()
  assert(captured.key === store.key)
  assert(await captured.deleteStacks(board.id, [a.id, uuidv7()]) === 1)
  assert((await store.stacks(board.id)).map((item) => item.id).join() === b.id && await store.stack(board.id, a.id) === null)
  assert(!await exists(join(root, 'edit', 'boards', board.id, 'stacks', a.id)))
  await store.renameStack(board.id, b.id, 'Renamed')
  assert((await store.stacks(board.id))[0].name === 'Renamed')
  const updated = await store.updateBoard(board.id, { name: 'Gone soon', setup: { model: 'm.safetensors', loras: [{ kind: 'base', name: 'l.safetensors', strength: 0.8 }] } })
  assert(updated.name === 'Gone soon' && (await store.board(board.id))?.setup.loras.length === 1)
  await store.deleteBoard(board.id)
  assert(await store.board(board.id) === null && !await exists(join(root, 'edit', 'boards', board.id)) && (await store.boards()).length === 0)
  await rejects(() => store.stacks(board.id), 'no longer exists')
}))

const enhanceWork = (stackId: string, from: string, over: Partial<EditWork> = {}): EditWork & { id: string } =>
  ({ id: uuidv7(), stackId, from, request: { operation: 'enhance', size: '2x', fit: 'contain', strength: 0.3 }, by: 'user', ...over })

test('an enhancement is an improved version, counted apart; one that becomes the original is not', () => withStore(async (store) => {
  const board = await store.createBoard({ name: 'Improved' })
  const stack = await store.importImage(board.id, { png: png(), name: 'p.png', origin: file('p.png') })
  const [improved, plain] = await store.addVersions(board.id, [enhanceWork(stack.id, stack.original), enhanceWork(stack.id, stack.original, { then: 'original' })])
  assert(improved.improved === true && plain.improved === false)
  await rejects(() => store.addVersions(board.id, [enhanceWork(stack.id, stack.original, { then: 'pick' })]), 'not a version to work from')
  assert((await store.stacks(board.id))[0].queued === 2, 'queued counts both kinds')
  await store.completeVersion(board.id, stack.id, improved.id, png(8, 6), {})
  let summary = (await store.stacks(board.id))[0]
  assert(summary.improved === 1 && summary.versions === 1 && summary.queued === 1, JSON.stringify(summary))
  await rejects(() => store.pick(board.id, stack.id, improved.id), 'cannot be picked')
  await rejects(() => store.addVersions(board.id, [edit(stack.id, improved.id)]), 'cannot be edited')
  // the enhancement that becomes the original changes the picture: the finished improved version goes
  await store.completeVersion(board.id, stack.id, plain.id, png(8, 6), {})
  const current = (await store.stack(board.id, stack.id))!
  summary = (await store.stacks(board.id))[0]
  assert(current.original === plain.id && !current.versions.some((version) => version.id === improved.id) && summary.improved === 0, JSON.stringify(summary))
}))

test('queueing other work, or changing the original, drops the finished improved versions with their pictures', () => withStore(async (store, root) => {
  const board = await store.createBoard({ name: 'Drop' })
  const stack = await store.importImage(board.id, { png: png(), name: 'p.png', origin: file('p.png') })
  const make = async () => {
    const [version] = await store.addVersions(board.id, [enhanceWork(stack.id, stack.original)])
    await store.completeVersion(board.id, stack.id, version.id, png(8, 6), {})
    return version.id
  }
  const path = (id: string) => join(root, 'edit', 'boards', board.id, 'stacks', stack.id, `${id}.png`)
  const first = await make()
  assert(await exists(path(first)))
  await store.addVersions(board.id, [edit(stack.id, stack.original)])
  assert(!(await store.stack(board.id, stack.id))!.versions.some((version) => version.id === first) && !await exists(path(first)), 'an edit drops it')
  // an improved enhancement queued beside an edit keeps what is there
  const second = await make()
  await store.addVersions(board.id, [enhanceWork(stack.id, stack.original)])
  assert((await store.stack(board.id, stack.id))!.versions.some((version) => version.id === second), 'another improved version does not')
  // making an improved version the original keeps it (as an ordinary version) and drops the others
  const third = await make()
  const made = await store.makeOriginal(board.id, stack.id, third, false)
  assert(made.original === third && made.versions.find((version) => version.id === third)?.improved === false, 'it stops being improved')
  assert(!made.versions.some((version) => version.id === second) && !await exists(path(second)), 'the others go')
}))

test('throwing out a picture an improved version was made from drops the improved versions; throwing out an improved one drops only it', () => withStore(async (store) => {
  const board = await store.createBoard({ name: 'Discard' })
  const stack = await store.importImage(board.id, { png: png(), name: 'p.png', origin: file('p.png') })
  const [child] = await store.addVersions(board.id, [edit(stack.id, stack.original)])
  await store.completeVersion(board.id, stack.id, child.id, png(8, 6), {})
  const [one, two] = await store.addVersions(board.id, [enhanceWork(stack.id, child.id), enhanceWork(stack.id, stack.original)])
  await store.completeVersion(board.id, stack.id, one.id, png(16, 12), {})
  await store.completeVersion(board.id, stack.id, two.id, png(16, 12), {})
  let current = await store.discard(board.id, stack.id, [two.id])
  assert(current.versions.some((version) => version.id === one.id) && !current.versions.some((version) => version.id === two.id), 'only that improved version went')
  current = await store.discard(board.id, stack.id, [child.id])
  assert(current.versions.length === 1 && current.versions[0].id === stack.original, 'the improved version of the discarded picture went with it')
  assert((await store.stacks(board.id))[0].improved === 0)
}))

test('pruning keeps only the original (or the original and the pick); queued work keeps what it starts from', () => withStore(async (store, root) => {
  const board = await store.createBoard({ name: 'Prune' })
  const stack = await store.importImage(board.id, { png: png(), name: 'p.png', origin: file('p.png') })
  const original = stack.original
  const path = (id: string) => join(root, 'edit', 'boards', board.id, 'stacks', stack.id, `${id}.png`)
  const made = async (from: string, work = edit) => {
    const [version] = await store.addVersions(board.id, [work(stack.id, from)])
    await store.completeVersion(board.id, stack.id, version.id, png(5, 5), {})
    return version.id
  }
  const a = await made(original)
  const b = await made(a)
  const c = await made(original)
  const improved = await made(c, enhanceWork)
  await store.pick(board.id, stack.id, c)
  let result = await store.prune(board.id, stack.id, 'pick', new Set())
  assert(result.removed === 3 && result.left === 0, JSON.stringify(result))
  assert(result.stack.versions.map((version) => version.id).join() === `${original},${c}` && result.stack.pick === c, 'the original and the pick stay')
  for (const id of [a, b, improved]) assert(!await exists(path(id)), 'their pictures are removed')
  // work still queued keeps the version it starts from; the original is the face again
  const e = await made(original)
  const [d] = await store.addVersions(board.id, [edit(stack.id, c)])
  result = await store.prune(board.id, stack.id, 'original', new Set())
  assert(result.removed === 1 && result.left === 2 && result.stack.pick === original, JSON.stringify(result))
  assert(!result.stack.versions.some((version) => version.id === e) && result.stack.versions.some((version) => version.id === c), 'c stays for d')
  // a version other work refers to stays too; once the work is done, the next prune takes the rest
  result = await store.prune(board.id, stack.id, 'original', new Set([c]))
  assert(result.removed === 0 && result.stack.versions.length === 3)
  await store.completeVersion(board.id, stack.id, d.id, png(5, 5), {})
  result = await store.prune(board.id, stack.id, 'original', new Set())
  assert(result.removed === 2 && result.left === 0 && result.stack.versions.length === 1, JSON.stringify(result))
  const summary = (await store.stacks(board.id))[0]
  assert(summary.versions === 1 && summary.face?.versionId === original)
}))
