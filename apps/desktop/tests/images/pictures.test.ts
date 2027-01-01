import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { mkdtemp, rm } from 'node:fs/promises'
import { test } from 'bun:test'
import { QWEN_ENGINE } from '../support/agent-docs.ts'
import { testWorkspaceConfiguration } from '../support/settings.ts'
import { createDiskFileStore } from '../../src/server/storage/file-store.ts'
import { createImageSessionStore } from '../../src/plugins/image-edit/make/server/session-store.ts'
import { scratchPictureAdapter } from '../../src/plugins/image-edit/make/server/picture-adapter.ts'
import { scratchPictureRef } from '../../src/plugins/image-edit/make/contracts/picture.ts'
import { copiedPicture, defaultStoredPicture } from '../../src/lib/pictures/carry.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
/** A complete 1x1 PNG. */
const PNG = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='), (c) => c.charCodeAt(0))

async function withStore(run: (root: ReturnType<typeof createDiskFileStore>, store: ReturnType<typeof createImageSessionStore>) => Promise<void>) {
  const root = await mkdtemp(join(tmpdir(), 'aistudio-pictures-test-'))
  try {
    const files = createDiskFileStore(root)
    await run(files, createImageSessionStore(files, () => {}, testWorkspaceConfiguration))
  } finally { await rm(root, { recursive: true, force: true }) }
}

test('a copied-in image reads as a picture with its stored block, and the adapter merges updates', async () => {
  await withStore(async (files, store) => {
    const session = await store.create({ name: 'Pictures', engine: QWEN_ENGINE })
    const source = { ...scratchPictureMetadataStub(), }
    const { imageId } = await store.addPicture(session.id, { png: PNG, label: 'Copy', picture: copiedPicture(source, 5) })
    const ref = scratchPictureRef(session.id, imageId)
    assert(scratchPictureAdapter.pathOf(ref) === `scratch/images/${session.id}/images/${imageId}/image.png`)
    assert(scratchPictureAdapter.refOf(scratchPictureAdapter.pathOf(ref)!)?.ref === ref.ref)
    assert(scratchPictureAdapter.refOf(`scratch/images/${session.id}/images/${imageId}/image.png.vision.json`) === null)
    const read = (await scratchPictureAdapter.metadata(files, ref))!
    assert(read.label === 'Copy' && read.width === 1 && read.made === null)
    assert(read.lineage.length === 1 && read.lineage[0].how === 'copied' && read.origin.by === 'generated')
    assert(await scratchPictureAdapter.update(files, ref, { judge: { state: 'unavailable', at: 9, reason: 'none' } }))
    const after = (await scratchPictureAdapter.metadata(files, ref))!
    assert(after.judge?.state === 'unavailable' && after.lineage.length === 1, 'the patch merged, the rest stayed')
    assert(!await scratchPictureAdapter.update(files, scratchPictureRef(session.id, '00000000-0000-4000-8000-000000000000'), {}), 'a missing image is gone')
  })
})

test('an image from before pictures carried metadata reads by its operation', async () => {
  await withStore(async (files, store) => {
    const session = await store.create({ name: 'Old', engine: QWEN_ENGINE })
    const { imageId } = await store.addPicture(session.id, { png: PNG, label: 'Old', picture: defaultStoredPicture('derived') })
    const path = `scratch/images/${session.id}/images/${imageId}/metadata.json`
    const record = JSON.parse(new TextDecoder().decode((await files.read(path, 1_000_000))!))
    delete record.picture
    await files.write(path, new TextEncoder().encode(JSON.stringify(record)), 'application/json', 1_000_000)
    const read = (await scratchPictureAdapter.metadata(files, scratchPictureRef(session.id, imageId)))!
    assert(read.origin.by === 'derived' && read.lineage.length === 0)
  })
})

function scratchPictureMetadataStub() {
  return {
    schema: 'aistudio.picture/1' as const, ref: { source: 'edit-version', ref: 'a/b' }, label: 'Source', width: 1, height: 1, bytes: 1, contentType: 'image/png' as const,
    createdAt: 1, made: null, ...defaultStoredPicture('generated'),
  }
}
