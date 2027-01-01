import { desktopBootstrap } from '~/lib/policies/bootstrap'
import type { PictureAdapter } from '~/server/pictures'
import { registerPictureAdapter } from '~/server/pictures'
import type { PictureMetadata, PictureRef, StoredPicture } from '~/lib/pictures/types'
import { parseScratchPictureRef, SCRATCH_PICTURE_SOURCE, scratchPictureRef } from '~/plugins/image-edit/make/contracts/picture'
import { SCRATCH_IMAGES } from '~/plugins/image-edit/make/contracts/storage'
import type { ScratchImageMetadata } from '~/plugins/image-edit/make/contracts/types'
import { createImageValidation } from '~/plugins/image-edit/make/contracts/validation'
import { scratchPictureMetadata, storedPictureOf } from '~/plugins/image-edit/make/domain/picture'
import { createAssetDocuments } from '~/server/storage/asset-validation'
import { createFiles, type FileStore } from '~/server/storage/file-store'

/**
 * Make's pictures for the picture registry (src/server/pictures): the `scratch-image` source, ref
 * `<sessionId>/<imageId>`. The record is the image's metadata.json; the stored block is its `picture` key. Reads take no
 * queue (whole documents are written at once); `update` goes through the workspace store's one write queue, the same the
 * session store's keep, rename and run steps use.
 */
const { parseScratchImageMetadata } = createImageValidation(null)

const imageDir = (sessionId: string, imageId: string) => `${SCRATCH_IMAGES}/${sessionId}/images/${imageId}`

/** The image's record, or null when it is gone or unreadable. */
async function readRecord(store: FileStore, sessionId: string, imageId: string): Promise<ScratchImageMetadata | null> {
  try {
    const value = await createAssetDocuments(() => createFiles(store)).read(`${imageDir(sessionId, imageId)}/metadata.json`)
    if (!value) return null
    const meta = parseScratchImageMetadata(value)
    return meta.id === imageId && meta.session.id === sessionId ? meta : null
  } catch { return null }
}

export const scratchPictureAdapter: PictureAdapter = {
  source: SCRATCH_PICTURE_SOURCE,
  plugin: 'image-edit',
  prefixes: [`${SCRATCH_IMAGES}/`],
  refOf(path: string): PictureRef | null {
    const match = /^scratch\/images\/([^/]+)\/images\/([^/]+)\/image\.png$/.exec(path)
    const ref = match ? scratchPictureRef(match[1], match[2]) : null
    return ref && parseScratchPictureRef(ref) ? ref : null
  },
  pathOf(ref: PictureRef): string | null {
    const named = parseScratchPictureRef(ref)
    return named ? `${imageDir(named.sessionId, named.imageId)}/image.png` : null
  },
  async metadata(store: FileStore, ref: PictureRef): Promise<PictureMetadata | null> {
    const named = parseScratchPictureRef(ref)
    const meta = named ? await readRecord(store, named.sessionId, named.imageId) : null
    return meta ? scratchPictureMetadata(meta) : null
  },
  async update(store: FileStore, ref: PictureRef, patch: Partial<StoredPicture>): Promise<boolean> {
    const named = parseScratchPictureRef(ref)
    if (!named) return false
    const files = createFiles(store)
    const documents = createAssetDocuments(() => files)
    return files.serial(async () => {
      const meta = await readRecord(store, named.sessionId, named.imageId)
      if (!meta) return false
      const next = parseScratchImageMetadata({ ...meta, picture: { ...storedPictureOf(meta), ...patch } })
      await documents.write(`${imageDir(named.sessionId, named.imageId)}/metadata.json`, next, desktopBootstrap.storage.documentReadBytes)
      return true
    })
  },
}

registerPictureAdapter(scratchPictureAdapter)
