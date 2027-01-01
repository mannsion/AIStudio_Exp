import { desktopBootstrap } from '~/lib/policies/bootstrap'
import type { PictureMetadata, PictureRef, StoredPicture } from '~/lib/pictures/types'
import { registerPictureAdapter, type PictureAdapter } from '~/server/pictures'
import { createAssetDocuments } from '~/server/storage/asset-validation'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { DETAIL_SESSIONS, detailFile, detailReferenceImage, detailVersionImage, type DetailSession } from '../../contracts/detail'
import {
  DETAIL_REFERENCE_SOURCE, DETAIL_VERSION_SOURCE, detailReferenceRef, detailVersionRef, parseDetailReferenceRef, parseDetailVersionRef,
} from '../../contracts/picture'
import { createDetailValidation } from '../../contracts/validation'
import { detailReferenceMetadata, detailReferenceStored, detailVersionMetadata, detailVersionStored } from '../../domain/picture'

/**
 * Detail's pictures for the picture registry (src/server/pictures): the `detail-version` source (ref `<sessionId>/<versionId>`)
 * and the `detail-reference` source (ref `<sessionId>/<referenceId>`). The record is the session's session.json; the stored
 * block is each version's and reference's `picture` key. Reads take no queue; `update` goes through the workspace store's
 * one write queue, the same the Detail store's own changes use.
 */
const { parseDetailSession } = createDetailValidation(null)

/** The session's document, or null when it is gone or unreadable. */
async function readSession(store: FileStore, sessionId: string): Promise<DetailSession | null> {
  try {
    const value = await createAssetDocuments(() => createFiles(store)).read(detailFile(sessionId))
    if (!value) return null
    const session = parseDetailSession(value)
    return session.id === sessionId ? session : null
  } catch { return null }
}

/** Merges the patch into one version's or reference's block, through the queue; false when it is gone. */
async function updateBlock(store: FileStore, sessionId: string, find: (session: DetailSession) => 'version' | 'reference' | null, id: string, patch: Partial<StoredPicture>): Promise<boolean> {
  const files = createFiles(store)
  const documents = createAssetDocuments(() => files)
  return files.serial(async () => {
    const session = await readSession(store, sessionId)
    const kind = session ? find(session) : null
    if (!session || !kind) return false
    const next = parseDetailSession(kind === 'version'
      ? { ...session, versions: session.versions.map((item) => item.id === id ? { ...item, picture: { ...detailVersionStored(item), ...patch } } : item) }
      : { ...session, references: session.references.map((item) => item.id === id ? { ...item, picture: { ...detailReferenceStored(item), ...patch } } : item) })
    await documents.write(detailFile(sessionId), next, desktopBootstrap.storage.documentReadBytes)
    return true
  })
}

export const detailVersionAdapter: PictureAdapter = {
  source: DETAIL_VERSION_SOURCE,
  plugin: 'image-edit',
  prefixes: [`${DETAIL_SESSIONS}/`],
  refOf(path: string): PictureRef | null {
    const match = /^edit\/detail\/([^/]+)\/versions\/([^/]+)\.png$/.exec(path)
    const ref = match ? detailVersionRef(match[1]!, match[2]!) : null
    return ref && parseDetailVersionRef(ref) ? ref : null
  },
  pathOf(ref: PictureRef): string | null {
    const named = parseDetailVersionRef(ref)
    return named ? detailVersionImage(named.sessionId, named.versionId) : null
  },
  async metadata(store: FileStore, ref: PictureRef): Promise<PictureMetadata | null> {
    const named = parseDetailVersionRef(ref)
    const session = named ? await readSession(store, named.sessionId) : null
    const version = session?.versions.find((item) => item.id === named?.versionId)
    return session && version ? detailVersionMetadata(session, version) : null
  },
  async update(store: FileStore, ref: PictureRef, patch: Partial<StoredPicture>): Promise<boolean> {
    const named = parseDetailVersionRef(ref)
    return named ? updateBlock(store, named.sessionId, (session) => session.versions.some((item) => item.id === named.versionId) ? 'version' : null, named.versionId, patch) : false
  },
}

export const detailReferenceAdapter: PictureAdapter = {
  source: DETAIL_REFERENCE_SOURCE,
  plugin: 'image-edit',
  prefixes: [`${DETAIL_SESSIONS}/`],
  refOf(path: string): PictureRef | null {
    const match = /^edit\/detail\/([^/]+)\/references\/([^/]+)\.png$/.exec(path)
    const ref = match ? detailReferenceRef(match[1]!, match[2]!) : null
    return ref && parseDetailReferenceRef(ref) ? ref : null
  },
  pathOf(ref: PictureRef): string | null {
    const named = parseDetailReferenceRef(ref)
    return named ? detailReferenceImage(named.sessionId, named.referenceId) : null
  },
  async metadata(store: FileStore, ref: PictureRef): Promise<PictureMetadata | null> {
    const named = parseDetailReferenceRef(ref)
    const session = named ? await readSession(store, named.sessionId) : null
    const reference = session?.references.find((item) => item.id === named?.referenceId)
    return session && reference ? detailReferenceMetadata(session, reference) : null
  },
  async update(store: FileStore, ref: PictureRef, patch: Partial<StoredPicture>): Promise<boolean> {
    const named = parseDetailReferenceRef(ref)
    return named ? updateBlock(store, named.sessionId, (session) => session.references.some((item) => item.id === named.referenceId) ? 'reference' : null, named.referenceId, patch) : false
  },
}

registerPictureAdapter(detailVersionAdapter)
registerPictureAdapter(detailReferenceAdapter)
