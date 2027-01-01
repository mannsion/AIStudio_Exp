import * as v from 'valibot'
import type { AppPolicies } from '~/lib/policies/schema'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import type { RunParameters } from '~/lib/image-inference/loras'
import { uuidv7 } from '~/lib/ids'
import { copiedPicture } from '~/lib/pictures/carry'
import { visionPathOf } from '~/lib/vision/types'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import type { SavedImage } from '~/server/image-runs/runner'
import { queueVision } from '~/server/vision'
import { thumbnail, thumbnailCache } from '~/server/image-runs/thumbnail'
import { readPolicies } from '~/server/policies/store'
import { createAssetDocuments, validateAssetChange } from '~/server/storage/asset-validation'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { activeFileStore } from '~/server/workspaces/session'
import {
  DETAIL_SESSIONS, detailFile, detailFolder, detailReferenceImage, detailVersionImage,
  type DetailImport, type DetailReference, type DetailSession, type DetailSessionSummary, type DetailVersion,
} from '../../contracts/detail'
import { createDetailValidation, editIdSchema } from '../../contracts/validation'
import * as detail from '../../domain/detail'
import { detailRunPicture, detailVersionMetadata } from '../../domain/picture'
import type { DetailStore, DetailWork } from '../context'
import './detail-pictures'

const clip = (text: string, length: number) => text.length > length ? text.slice(0, length) : text
const newestFirst = (a: DetailSessionSummary, b: DetailSessionSummary) => a.id < b.id ? 1 : a.id > b.id ? -1 : 0

function createBoundDetailStore(source: FileStore, policies: AppPolicies) {
  const validation = createDetailValidation(policies)
  const stored = createDetailValidation(null)
  const files = () => createFiles(source)
  const documents = createAssetDocuments(files)
  const MAX_DOCUMENT_BYTES = policies.storage.sessionBytes
  const MAX_IMPORT_BYTES = Math.min(policies.edit.import.maxBytes, desktopBootstrap.storage.binaryReadBytes)
  // a result can be bigger than an import (an enhanced picture), up to the scratchpad's own image ceiling
  const MAX_RESULT_BYTES = Math.min(Math.max(policies.edit.import.maxBytes, policies.storage.scratchImageBytes), desktopBootstrap.storage.binaryReadBytes)
  // a picture's label is its name, so a name stays within both bounds
  const nameChars = Math.min(policies.validation.nameChars, policies.validation.labelChars)
  const ids = (sessionId: string, other?: string) => {
    v.parse(editIdSchema, sessionId)
    if (other !== undefined) v.parse(editIdSchema, other)
  }

  async function readSession(sessionId: string): Promise<DetailSession | null> {
    ids(sessionId)
    const value = await documents.read(detailFile(sessionId))
    if (!value) return null
    const session = stored.parseDetailSession(value)
    if (session.id !== sessionId) throw new Error('Session identity does not match its folder.')
    return session
  }

  async function requireSession(sessionId: string): Promise<DetailSession> {
    const session = await readSession(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    return session
  }

  async function saveSession(session: DetailSession, bytes = MAX_DOCUMENT_BYTES) {
    const previous = await readSession(session.id).catch(() => null)
    validateAssetChange(validation.sessionSchema, session, previous ?? undefined)
    await documents.write(detailFile(session.id), session, bytes)
    return session
  }

  const update = (sessionId: string, change: (session: DetailSession) => DetailSession) =>
    files().serial(async () => saveSession(change(await requireSession(sessionId))))

  /** A picture and the vision record beside it. */
  async function removePicture(path: string) {
    await files().remove(path)
    await files().remove(visionPathOf(path))
  }

  async function readPicture(path: string): Promise<Uint8Array | null> {
    const bytes = await files().readBytes(path, desktopBootstrap.storage.binaryReadBytes)
    if (bytes && !isCompletePng(bytes)) throw new Error('The image is damaged or was changed outside AIStudio.')
    return bytes
  }

  function checkPng(png: Uint8Array, maxBytes: number) {
    if (!isCompletePng(png)) throw new Error('The file is not a valid PNG image.')
    if (png.byteLength > maxBytes) throw new Error(`The picture is larger than the ${Math.floor(maxBytes / 1_000_000)} MB limit.`)
    const size = pngSize(png)
    if (!(size.width > 0 && size.height > 0)) throw new Error('The picture has no size.')
    return size
  }

  /** The new reference's name: the one given (refused with a sentence when it cannot be used), else made from the picture's name (a file's extension left off) and made unique. */
  function nameFor(session: DetailSession, given: string | undefined, fallback: string) {
    if (given === undefined) return detail.uniqueName(detail.nameFromLabel(fallback), session.references.map((reference) => reference.name))
    const problem = detail.referenceNameProblem(given, session.references)
    if (problem) throw new Error(problem)
    return given.trim()
  }

  async function complete(sessionId: string, versionId: string, png: Uint8Array, recorded: RunParameters) {
    if (!isCompletePng(png)) throw new Error('ComfyUI returned an invalid PNG.')
    const session = await requireSession(sessionId)
    const size = checkPng(png, MAX_RESULT_BYTES)
    const finished = detail.markComplete(session, versionId, { ...size, bytes: png.byteLength }, recorded)
    await files().writeBytes(detailVersionImage(sessionId, versionId), png, 'image/png', MAX_RESULT_BYTES)
    return await saveSession(finished)
  }

  return {
    sessions: async (): Promise<DetailSessionSummary[]> => {
      const found = new Set<string>()
      const pattern = new RegExp(`^${DETAIL_SESSIONS}/([^/]+)/session\\.json$`)
      for (const file of await files().list(DETAIL_SESSIONS)) {
        const match = pattern.exec(file.path)
        if (match && v.is(editIdSchema, match[1])) found.add(match[1])
      }
      const out: DetailSessionSummary[] = []
      for (const id of found) {
        const session = await readSession(id).catch(() => null)
        if (session) out.push(detail.summarize(session))
      }
      return out.sort(newestFirst)
    },
    session: (sessionId: string) => readSession(sessionId),
    createSession: (input: { name: string; description?: string; setup?: DetailSession['setup'] }) => files().serial(async (): Promise<DetailSession> => {
      const now = Date.now()
      const session = detail.newSession({ id: uuidv7(now), name: v.parse(validation.nameSchema, input.name), description: input.description, setup: input.setup, now })
      await saveSession(session)
      return session
    }),
    updateSession: (sessionId: string, patch: { name?: string; description?: string; setup?: DetailSession['setup'] }) => update(sessionId, (session) => ({
      ...session,
      ...(patch.name !== undefined ? { name: patch.name } : {}),
      ...(patch.description !== undefined ? { description: patch.description } : {}),
      ...(patch.setup !== undefined ? { setup: patch.setup } : {}),
      updatedAt: Date.now(),
    })),
    deleteSession: (sessionId: string) => files().serial(async () => {
      ids(sessionId)
      await files().remove(detailFolder(sessionId), true)
    }),

    importImage: (sessionId: string, input: DetailImport) => files().serial(async () => {
      const session = await requireSession(sessionId)
      const size = checkPng(input.png, MAX_IMPORT_BYTES)
      const name = v.parse(validation.nameSchema, clip(input.name.trim(), nameChars))
      const origin = validation.parseDetailOrigin(input.origin)
      const image = { ...size, bytes: input.png.byteLength }
      const id = uuidv7()
      if (input.role === 'main') {
        if (session.versions.length >= policies.edit.versionsMax) throw new Error(`A session holds at most ${policies.edit.versionsMax} versions. Throw some out first.`)
        const path = detailVersionImage(sessionId, id)
        try {
          await files().writeBytes(path, input.png, 'image/png', MAX_IMPORT_BYTES)
          const imported = detail.importedVersion({ id, label: name, origin, image })
          const saved = await saveSession(detail.withImportedMain(session, input.picture ? { ...imported, picture: input.picture } : imported))
          // Read in the background; the import is not held up by it. A copy brings its vision record along and is not read again.
          if (!input.picture?.vision) queueVision([{ store: source, path, bytes: input.png }])
          return { session: saved, versionId: id, referenceId: null }
        } catch (error) {
          await removePicture(path).catch(() => {})
          throw error
        }
      }
      const reference: DetailReference = {
        id, name: nameFor(session, input.referenceName, name), note: clip(input.note?.trim() ?? '', policies.validation.descriptionChars), origin, image, addedAt: Date.now(), ...input.picture ? { picture: input.picture } : {},
      }
      const next = detail.addReference(session, reference, policies.edit.stacksMax)
      const path = detailReferenceImage(sessionId, id)
      try {
        await files().writeBytes(path, input.png, 'image/png', MAX_IMPORT_BYTES)
        const saved = await saveSession(next)
        if (!input.picture?.vision) queueVision([{ store: source, path, bytes: input.png }])
        return { session: saved, versionId: null, referenceId: id }
      } catch (error) {
        await removePicture(path).catch(() => {})
        throw error
      }
    }),
    addReferenceFromVersion: (sessionId: string, versionId: string, name: string) => files().serial(async (): Promise<DetailSession> => {
      ids(sessionId, versionId)
      const session = await requireSession(sessionId)
      const version = detail.requireVersion(session, versionId)
      if (version.status !== 'complete' || !version.image) throw new Error('That version has no picture yet.')
      const png = await readPicture(detailVersionImage(sessionId, versionId))
      if (!png) throw new Error('That version\'s picture is missing.')
      const id = uuidv7()
      const reference: DetailReference = {
        id, name: nameFor(session, name, name), note: '', origin: { by: 'version', versionId }, image: version.image, addedAt: Date.now(),
      }
      // a copy of the version's picture: what it knows comes along (vision included) with one more lineage step
      const known = detailVersionMetadata(session, version)
      if (known) reference.picture = copiedPicture(known, Date.now())
      const next = detail.addReference(session, reference, policies.edit.stacksMax)
      const path = detailReferenceImage(sessionId, id)
      try {
        await files().writeBytes(path, png, 'image/png', MAX_RESULT_BYTES)
        const saved = await saveSession(next)
        if (!reference.picture?.vision) queueVision([{ store: source, path, bytes: png }])
        return saved
      } catch (error) {
        await removePicture(path).catch(() => {})
        throw error
      }
    }),
    renameReference: (sessionId: string, referenceId: string, name: string) => update(sessionId, (session) => detail.renameReference(session, referenceId, name)),
    setReferenceNote: (sessionId: string, referenceId: string, note: string) =>
      update(sessionId, (session) => detail.setReferenceNote(session, referenceId, clip(note.trim(), policies.validation.descriptionChars))),
    removeReference: (sessionId: string, referenceId: string) => files().serial(async (): Promise<DetailSession> => {
      ids(sessionId, referenceId)
      const saved = await saveSession(detail.removeReference(await requireSession(sessionId), referenceId))
      await removePicture(detailReferenceImage(sessionId, referenceId))
      return saved
    }),

    addVersions: (sessionId: string, work: readonly (DetailWork & { id: string })[]) => files().serial(async (): Promise<DetailVersion[]> => {
      let session = await requireSession(sessionId)
      const now = Date.now()
      const made: DetailVersion[] = []
      for (const item of work) {
        ids(sessionId, item.id)
        const request = validation.parseDetailRequest(item.request)
        const parent = detail.requireVersion(session, item.from)
        const version: DetailVersion = {
          id: item.id, parentId: item.from, operation: request.operation, status: 'queued',
          label: clip(item.label.trim() || detail.defaultLabel(request), policies.validation.labelChars), request, used: item.used,
          batch: item.batch, by: item.by, origin: null, workflow: null, parameters: {}, image: null, error: null, createdAt: now, startedAt: null, finishedAt: null,
          picture: detailRunPicture(sessionId, parent, request, item.used, now),
        }
        v.parse(validation.versionSchema, version)
        session = detail.addQueued(session, [version], policies.edit.versionsMax)
        made.push(version)
      }
      await saveSession(session)
      return made
    }),
    startVersion: (sessionId: string, versionId: string, planned: { workflow: string; parameters: RunParameters }) =>
      update(sessionId, (session) => detail.markRunning(session, versionId, planned)),
    completeVersionSaved: (sessionId: string, versionId: string, png: Uint8Array, recorded: RunParameters) => files().serial(async (): Promise<SavedImage> => {
      ids(sessionId, versionId)
      await complete(sessionId, versionId, png, recorded)
      return { store: source, path: detailVersionImage(sessionId, versionId) }
    }),
    failVersion: (sessionId: string, versionId: string, status: 'failed' | 'cancelled', error: string | null) => files().serial(async () => {
      const session = await requireSession(sessionId)
      const next = detail.markFailed(session, versionId, status, error === null ? null : clip(error, policies.validation.errorChars))
      return next === session ? session : saveSession(next)
    }),
    requeueVersion: (sessionId: string, versionId: string) => update(sessionId, (session) => detail.requeue(session, versionId)),

    makeMain: (sessionId: string, versionId: string) => update(sessionId, (session) => detail.makeMain(session, versionId)),
    undoMain: (sessionId: string) => update(sessionId, detail.undoMain),
    discard: (sessionId: string, versionIds: readonly string[]) => files().serial(async () => {
      const { session, removed } = detail.discardVersions(await requireSession(sessionId), versionIds)
      if (!removed.length) return session
      const saved = await saveSession(session)
      for (const id of removed) await removePicture(detailVersionImage(sessionId, id))
      return saved
    }),
    reset: (sessionId: string) => files().serial(async () => {
      const { session, removed } = detail.emptyVersions(await requireSession(sessionId))
      const saved = await saveSession(session)
      for (const id of removed) await removePicture(detailVersionImage(sessionId, id))
      return saved
    }),

    readImage: (sessionId: string, versionId: string) => {
      ids(sessionId, versionId)
      return readPicture(detailVersionImage(sessionId, versionId))
    },
    readReferenceImage: (sessionId: string, referenceId: string) => {
      ids(sessionId, referenceId)
      return readPicture(detailReferenceImage(sessionId, referenceId))
    },
    thumbnail: async (sessionId: string, kind: 'version' | 'reference', id: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null> => {
      ids(sessionId, id)
      const path = kind === 'version' ? detailVersionImage(sessionId, id) : detailReferenceImage(sessionId, id)
      const { edges, quality, cacheBytes } = policies.ui.gallery.thumbnails
      const size = edges.find((value) => value >= edge) ?? edges.at(-1)!
      const key = `${source.key}\n${source.incarnation ?? ''}\n${path}@${size}`
      return thumbnailCache.get(key, cacheBytes, () => readPicture(path), (image) => thumbnail(image, size, quality) ?? { bytes: image, type: 'image/png' })
    },
    pending: async (sessionId: string): Promise<DetailVersion[]> => {
      const session = await readSession(sessionId)
      return (session?.versions ?? [])
        .filter((version) => version.status === 'queued' || version.status === 'running')
        .sort((a, b) => a.createdAt - b.createdAt || (a.id < b.id ? -1 : 1))
    },
  }
}

type Bound = ReturnType<typeof createBoundDetailStore>

/** Bound to whichever workspace is open (or, captured, to the one open when the work began) and one policy snapshot. */
export function createDetailStore(source: FileStore | (() => FileStore) = activeFileStore, policies: () => Promise<AppPolicies> = readPolicies): DetailStore {
  const workspace = () => typeof source === 'function' ? source() : source
  const call = <K extends keyof Bound>(name: K) =>
    (async (...args: unknown[]) => (createBoundDetailStore(workspace(), await policies())[name] as (...values: unknown[]) => unknown)(...args)) as Bound[K]
  return {
    async capture(captured?: AppPolicies) {
      const snapshot = structuredClone(captured ?? await policies())
      return createDetailStore(workspace(), async () => snapshot)
    },
    get key() { return workspace().key },
    sessions: call('sessions'), session: call('session'), createSession: call('createSession'), updateSession: call('updateSession'), deleteSession: call('deleteSession'),
    importImage: call('importImage'), addReferenceFromVersion: call('addReferenceFromVersion'), renameReference: call('renameReference'),
    setReferenceNote: call('setReferenceNote'), removeReference: call('removeReference'),
    addVersions: call('addVersions'), startVersion: call('startVersion'), completeVersionSaved: call('completeVersionSaved'), failVersion: call('failVersion'), requeueVersion: call('requeueVersion'),
    makeMain: call('makeMain'), undoMain: call('undoMain'), discard: call('discard'), reset: call('reset'),
    readImage: call('readImage'), readReferenceImage: call('readReferenceImage'), thumbnail: call('thumbnail'), pending: call('pending'),
  }
}

export const detailStore = createDetailStore()
