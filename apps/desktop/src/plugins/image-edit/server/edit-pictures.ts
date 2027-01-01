import { desktopBootstrap } from '~/lib/policies/bootstrap'
import type { PictureMetadata, PictureRef, StoredPicture } from '~/lib/pictures/types'
import { registerPictureAdapter, type PictureAdapter } from '~/server/pictures'
import { createAssetDocuments } from '~/server/storage/asset-validation'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { EDIT_PICTURE_SOURCE, editPictureRef, parseEditPictureRef } from '../contracts/picture'
import { EDIT_BOARDS, stackFile, versionImage } from '../contracts/storage'
import type { EditStack } from '../contracts/types'
import { createEditValidation } from '../contracts/validation'
import { editVersionMetadata, editVersionStored } from '../domain/picture'

/**
 * Bulk's versions for the picture registry (src/server/pictures): the `edit-version` source, ref `<boardId>/<stackId>/<versionId>`.
 * The record is the stack's stack.json; the stored block is each version's `picture` key. Reads take no queue (whole
 * documents are written at once); `update` goes through the workspace store's one write queue, the same the board store's
 * own changes use.
 */
const { parseEditStack } = createEditValidation(null)

/** The stack's document, or null when it is gone or unreadable. */
async function readStack(store: FileStore, boardId: string, stackId: string): Promise<EditStack | null> {
  try {
    const value = await createAssetDocuments(() => createFiles(store)).read(stackFile(boardId, stackId))
    if (!value) return null
    const stack = parseEditStack(value)
    return stack.id === stackId ? stack : null
  } catch { return null }
}

export const editPictureAdapter: PictureAdapter = {
  source: EDIT_PICTURE_SOURCE,
  plugin: 'image-edit',
  prefixes: [`${EDIT_BOARDS}/`],
  refOf(path: string): PictureRef | null {
    const match = /^edit\/boards\/([^/]+)\/stacks\/([^/]+)\/([^/]+)\.png$/.exec(path)
    const ref = match ? editPictureRef(match[1]!, match[2]!, match[3]!) : null
    return ref && parseEditPictureRef(ref) ? ref : null
  },
  pathOf(ref: PictureRef): string | null {
    const named = parseEditPictureRef(ref)
    return named ? versionImage(named.boardId, named.stackId, named.versionId) : null
  },
  async metadata(store: FileStore, ref: PictureRef): Promise<PictureMetadata | null> {
    const named = parseEditPictureRef(ref)
    const stack = named ? await readStack(store, named.boardId, named.stackId) : null
    const version = stack?.versions.find((item) => item.id === named?.versionId)
    return stack && version ? editVersionMetadata(named!.boardId, stack, version) : null
  },
  async update(store: FileStore, ref: PictureRef, patch: Partial<StoredPicture>): Promise<boolean> {
    const named = parseEditPictureRef(ref)
    if (!named) return false
    const files = createFiles(store)
    const documents = createAssetDocuments(() => files)
    return files.serial(async () => {
      const stack = await readStack(store, named.boardId, named.stackId)
      const version = stack?.versions.find((item) => item.id === named.versionId)
      if (!stack || !version) return false
      const next = parseEditStack({
        ...stack, versions: stack.versions.map((item) => item.id === version.id ? { ...item, picture: { ...editVersionStored(item), ...patch } } : item),
      })
      await documents.write(stackFile(named.boardId, named.stackId), next, desktopBootstrap.storage.documentReadBytes)
      return true
    })
  },
}

registerPictureAdapter(editPictureAdapter)
