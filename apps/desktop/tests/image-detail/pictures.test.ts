import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { TEST_POLICIES } from '../support/settings.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { encodePng } from '../../src/server/image-runs/thumbnail.ts'
import { uuidv7 } from '../../src/lib/ids.ts'
import { copiedPicture } from '../../src/lib/pictures/carry.ts'
import { copyInto, pictureAt, readPicture, updatePicture } from '../../src/server/pictures/index.ts'
import { createDetailStore } from '../../src/plugins/image-edit/server/detail/detail-store.ts'
import { createEditStore } from '../../src/plugins/image-edit/server/edit-store.ts'
import { detailReferenceRef, detailVersionRef, editPictureRef } from '../../src/plugins/image-edit/contracts/picture.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const png = (shade = 128) => encodePng({ width: 4, height: 3, channels: 3, data: new Uint8Array(4 * 3 * 3).fill(shade) })
const file = (name: string) => ({ by: 'file' as const, filename: name })

async function withStores(run: (stores: { edit: ReturnType<typeof createEditStore>; detail: ReturnType<typeof createDetailStore>; files: ReturnType<typeof createDiskFileStore> }) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-edit-pictures-'))
  const files = createDiskFileStore(root)
  try { await run({ edit: createEditStore(files, async () => TEST_POLICIES), detail: createDetailStore(files, async () => TEST_POLICIES), files }) } finally { await rm(root, { recursive: true, force: true }) }
}

test('a Bulk version is a picture: found by its path, with metadata derived from the record, and updated through the store', () => withStores(async ({ edit, files }) => {
  const board = await edit.createBoard({ name: 'Board' })
  const stack = await edit.importImage(board.id, { png: png(), name: 'man.png', origin: file('man.png') })
  const ref = editPictureRef(board.id, stack.id, stack.original)
  const path = `edit/boards/${board.id}/stacks/${stack.id}/${stack.original}.png`
  assert(pictureAt(path)?.ref.ref === ref.ref, 'the path names the picture')
  assert(!pictureAt(`edit/boards/${board.id}/stacks/${stack.id}/${stack.original}.thumb.jpg`), 'a thumbnail is no picture')

  const read = await readPicture(files, ref)
  assert(read && read.metadata.width === 4 && read.metadata.label === 'man.png' && read.metadata.made === null, 'an original has no run')
  assert(read.metadata.origin.by === 'derived' && read.metadata.lineage.length === 0, 'an older record reads as the plugin\'s own')

  assert(await updatePicture(files, ref, { judge: { state: 'unavailable', at: 1, reason: 'none' } }, 'test'))
  assert((await readPicture(files, ref))?.metadata.judge?.state === 'unavailable', 'the stored block is merged in')
  assert((await edit.stack(board.id, stack.id))?.versions[0]?.picture?.judge?.state === 'unavailable', 'and kept on the version')
  assert(!await updatePicture(files, editPictureRef(board.id, stack.id, uuidv7()), {}, 'test'), 'a missing version is gone')
}))

test('a version a run makes carries edited origin and lineage from its parent and reference, and a copy keeps what the source knew', () => withStores(async ({ edit, files }) => {
  const board = await edit.createBoard({ name: 'Board' })
  const base = await edit.importImage(board.id, { png: png(), name: 'man.png', origin: file('man.png') })
  const other = await edit.importImage(board.id, { png: png(200), name: 'hat.png', origin: file('hat.png') })
  const id = uuidv7()
  await edit.addVersions(board.id, [{
    id, stackId: base.id, from: base.original, by: 'user',
    request: { operation: 'edit', instruction: 'Put the hat on the man.', reference: { stackId: other.id, versionId: other.original } },
  }])
  await edit.startVersion(board.id, base.id, id, { workflow: 'qwen-image-edit', parameters: { seed: 7 } })
  await edit.completeVersionSaved(board.id, base.id, id, png(90), { seed: 7 })
  const ref = editPictureRef(board.id, base.id, id)
  const made = (await readPicture(files, ref))!.metadata
  assert(made.origin.by === 'edited' && made.lineage.length === 2, 'edited, from the parent and the reference')
  assert(made.lineage[0]!.how === 'edited' && made.lineage[1]!.how === 'reference' && made.lineage[1]!.label === 'hat.png')
  assert(made.made?.prompt === 'Put the hat on the man.' && made.made.seed === 7 && made.made.references.length === 1)

  await updatePicture(files, ref, { judge: { state: 'unavailable', at: 1, reason: 'none' } }, 'test')
  const copy = await copyInto(files, ref, 5)
  assert(copy && copy.stored.judge?.state === 'unavailable' && copy.stored.lineage.at(-1)?.how === 'copied' && copy.stored.origin.by === 'edited', 'a copy keeps the judge and adds a step')
  const stack = await edit.importImage(board.id, { png: copy.png, name: 'copy', origin: file('copy'), picture: copy.stored })
  assert((await readPicture(files, editPictureRef(board.id, stack.id, stack.original)))?.metadata.judge?.state === 'unavailable', 'the copy keeps it in its new place')
}))

test('Detail versions and references are pictures with their own sources', () => withStores(async ({ detail, files }) => {
  const session = await detail.createSession({ name: 'Hat test' })
  const main = await detail.importImage(session.id, { png: png(), name: 'man.png', origin: file('man.png'), role: 'main' })
  const known = copiedPicture({ ...(await readPicture(files, detailVersionRef(session.id, main.versionId!)))!.metadata }, 9)
  const hat = await detail.importImage(session.id, { png: png(200), name: 'hat', origin: file('hat'), role: 'reference', picture: known })
  const hatRef = detailReferenceRef(session.id, hat.referenceId!)
  assert(pictureAt(`edit/detail/${session.id}/references/${hat.referenceId}.png`)?.ref.source === 'detail-reference')
  assert(pictureAt(`edit/detail/${session.id}/versions/${main.versionId}.png`)?.ref.source === 'detail-version')
  const reference = (await readPicture(files, hatRef))!.metadata
  assert(reference.label === 'hat' && reference.lineage.at(-1)?.how === 'copied', 'the stored block came with the import')

  const id = uuidv7()
  await detail.addVersions(session.id, [{ id, from: main.versionId!, request: { operation: 'edit', instruction: 'Hat on the man.' }, label: '', used: [{ id: hat.referenceId!, name: 'hat' }], batch: null, by: 'user' }])
  await detail.startVersion(session.id, id, { workflow: 'qwen-image-edit', parameters: {} })
  await detail.completeVersionSaved(session.id, id, png(60), {})
  const version = (await readPicture(files, detailVersionRef(session.id, id)))!.metadata
  assert(version.origin.by === 'edited' && version.lineage[1]?.ref.source === 'detail-reference' && version.lineage[1].label === 'hat')

  assert(await updatePicture(files, hatRef, { judge: { state: 'unavailable', at: 2, reason: 'none' } }, 'test'))
  assert((await detail.session(session.id))?.references[0]?.picture?.judge?.state === 'unavailable')
}))
