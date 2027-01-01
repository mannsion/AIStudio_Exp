import { uuidv7 } from '~/lib/ids'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import { createFiles, type FileStore, type StoredFile } from '~/server/storage/file-store'
import { processSingleton } from '~/server/process-singleton'
import { activeFileStore } from '~/server/workspaces/session'
import {
  mediaData, mediaFile, mediaFolder, mediaThumb, SCRATCH_ROOT, scratchFolder, sessionFile, runFile, takeClip, takeFile, takeFolder, takeLast, takePoster, takeSheet,
} from '../contracts/storage'
import { mergeStored, readStoredPicture } from '../../contracts/pictures'
import { mediaStored } from '../domain/pictures'
import type { MediaItem, ScratchSession, ScratchTake, ScratchView } from '../contracts/types'
import { upgradeSession } from '../domain/defaults'
import { summarize } from '../domain/view'
import type { ScratchStore } from './context'
import type { H3Run } from '../domain/h3run'

const DOCUMENT_BYTES = desktopBootstrap.storage.documentReadBytes
const IMAGE_BYTES = desktopBootstrap.storage.binaryReadBytes
/** The most one clip or media file may weigh. */
const BIG_BYTES = 8 * 1024 ** 3
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

const id = (value: string, what = 'id') => {
  if (!UUID.test(value)) throw new Error(`Invalid ${what}.`)
  return value
}

/** A write that names a revision older than the session's (someone else changed it first). */
export class ScratchConflictError extends Error {
  constructor(readonly expected: number, readonly actual: number) {
    super('This session changed while you were editing it. Reload it and try again.')
    this.name = 'ScratchConflictError'
  }
}

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)

/**
 * The takes and media items parsed once, by the file they came from. Reading a view lists both folders anyway, and a listing says
 * every file's size and time, so a document whose file has not been touched is taken from here instead of read and parsed again:
 * a test with hundreds of takes is read in full on its first view and nearly for free after, however often the page asks (every
 * change used to re-read and re-parse the lot). A file the store changed shows a new size or time and is read again, so an agent's
 * write or an edit outside the app is never missed. Keyed by the store and its incarnation, so workspaces never share entries.
 */
const parsedDocs = processSingleton('video.scratch.docs', () => new Map<string, { mtime: number; size: number; doc: unknown }>())
const PARSED_LIMIT = 20_000

/** The cached parse of `file`, else `read` run and kept. A listing entry whose size or time moved is read again. */
async function parsedDoc<T>(storeKey: string, file: StoredFile, read: () => Promise<T | null>): Promise<T | null> {
  const key = `${storeKey}\n${file.path}`
  const had = parsedDocs.get(key)
  if (had && had.mtime === file.mtime && had.size === file.size) return had.doc as T | null
  const doc = await read()
  // the oldest entries go first; the map keeps insertion order, and a re-read deletes its key before setting it again
  if (parsedDocs.size >= PARSED_LIMIT) for (const old of [...parsedDocs.keys()].slice(0, parsedDocs.size - PARSED_LIMIT + 1)) parsedDocs.delete(old)
  parsedDocs.delete(key)
  parsedDocs.set(key, { mtime: file.mtime, size: file.size, doc })
  return doc
}

function createBoundStore(source: FileStore, capture: () => ScratchStore): ScratchStore {
  const files = createFiles(source)
  const cacheKey = `${source.key}\n${source.incarnation ?? ''}`

  /** Every `<folder>/<id>/<name>` file of a session's folder, with its size and time (one listing per read). */
  async function docFiles(prefix: string, pattern: RegExp): Promise<{ id: string; file: StoredFile }[]> {
    const found: { id: string; file: StoredFile }[] = []
    for (const file of await files.list(prefix)) {
      const match = pattern.exec(file.path)
      if (match) found.push({ id: match[1]!, file })
    }
    return found
  }

  /** One stored document; null when missing. A document that does not belong to its folder is an error. */
  async function readDoc<T extends { id: string }>(path: string, expected: string, what: string, shape: (value: Record<string, unknown>) => boolean): Promise<T | null> {
    const value = await files.readJson(path, DOCUMENT_BYTES)
    if (value === null) return null
    if (!isObject(value) || value.id !== expected || !shape(value)) throw new Error(`The ${what} does not match its folder.`)
    return value as unknown as T
  }
  const writeDoc = (path: string, value: unknown) => files.writeJson(path, value, DOCUMENT_BYTES)

  async function ids(prefix: string, pattern: RegExp): Promise<string[]> {
    const found = new Set<string>()
    for (const file of await files.list(prefix)) {
      const match = pattern.exec(file.path)
      if (match) found.add(match[1]!)
    }
    return [...found]
  }

  async function writeBig(path: string, content: ReadableStream<Uint8Array> | Uint8Array, type: string): Promise<number> {
    if (content instanceof Uint8Array) {
      if (content.byteLength > BIG_BYTES) throw new Error('The file is too large.')
      if (!files.store.writeFrom) { await files.writeBytes(path, content, type, BIG_BYTES); return content.byteLength }
      return await files.store.writeFrom(path, new Blob([content as BlobPart]).stream(), type, BIG_BYTES)
    }
    if (files.store.writeFrom) return await files.store.writeFrom(path, content, type, BIG_BYTES)
    const bytes = new Uint8Array(await new Response(content).arrayBuffer())
    await files.writeBytes(path, bytes, type, BIG_BYTES)
    return bytes.byteLength
  }
  const openFile = async (path: string, range?: { start: number; end?: number }) => {
    if (files.store.openRead) return await files.store.openRead(path, range)
    const bytes = await files.store.read(path, BIG_BYTES)
    if (!bytes) return null
    const slice = range ? bytes.slice(range.start, range.end === undefined ? undefined : range.end + 1) : bytes
    return new Blob([slice as BlobPart]).stream()
  }

  // ---- sessions --------------------------------------------------------------------------
  async function readSession(sessionId: string): Promise<ScratchSession | null> {
    const raw = await readDoc<ScratchSession>(sessionFile(id(sessionId, 'session id')), sessionId, 'session', (value) => typeof value.name === 'string')
    return raw ? upgradeSession(raw, raw.video?.mode ?? 'quality') : null
  }
  async function requireSession(sessionId: string): Promise<ScratchSession> {
    const session = await readSession(sessionId)
    if (!session) throw new Error('This session no longer exists.')
    return session
  }

  // ---- media ----------------------------------------------------------------------------
  const readMediaDoc = (sessionId: string, mediaId: string) =>
    readDoc<MediaItem>(mediaFile(id(sessionId), id(mediaId, 'media id')), mediaId, 'media item', (value) => typeof value.kind === 'string' && typeof value.label === 'string')
      .then((item) => {
        if (!item) return item
        // the picture block is read in its shape; a damaged one reads as none
        const { picture, ...rest } = item
        const stored = readStoredPicture(picture)
        return stored ? { ...rest, picture: stored } : rest as MediaItem
      })
  async function mediaOf(sessionId: string): Promise<MediaItem[]> {
    id(sessionId)
    const found = await docFiles(`${scratchFolder(sessionId)}media`, new RegExp(`^${SCRATCH_ROOT}/${sessionId}/media/([^/]+)/media\\.json$`))
    const all = await Promise.all(found.map(({ id: mediaId, file }) => parsedDoc(cacheKey, file, () => readMediaDoc(sessionId, mediaId)).catch(() => null)))
    return all.filter((item): item is MediaItem => item !== null).sort((a, b) => a.createdAt - b.createdAt || (a.id < b.id ? -1 : 1))
  }
  async function requireMedia(sessionId: string, mediaId: string): Promise<MediaItem> {
    const item = await readMediaDoc(sessionId, mediaId)
    if (!item) throw new Error('This media item no longer exists.')
    return item
  }

  // ---- takes ----------------------------------------------------------------------------
  /** A take as it is today: one made before the string has no row. */
  const upgradeTake = (take: ScratchTake): ScratchTake => ({ ...take, rowId: take.rowId ?? null })
  const readTake = async (sessionId: string, takeId: string) => {
    const take = await readDoc<ScratchTake>(takeFile(id(sessionId), id(takeId, 'take id')), takeId, 'take', (value) => typeof value.number === 'number' && isObject(value.clip))
    return take && upgradeTake(take)
  }
  async function takesOf(sessionId: string): Promise<ScratchTake[]> {
    id(sessionId)
    const found = await docFiles(`${scratchFolder(sessionId)}takes`, new RegExp(`^${SCRATCH_ROOT}/${sessionId}/takes/([^/]+)/take\\.json$`))
    const all = await Promise.all(found.map(({ id: takeId, file }) => parsedDoc(cacheKey, file, () => readTake(sessionId, takeId)).catch(() => null)))
    return all.filter((item): item is ScratchTake => item !== null).sort((a, b) => b.number - a.number)
  }
  async function requireTake(sessionId: string, takeId: string): Promise<ScratchTake> {
    const take = await readTake(sessionId, takeId)
    if (!take) throw new Error('This take no longer exists.')
    return take
  }

  const store: ScratchStore = {
    capture: () => capture(),
    key: source.key,
    source,

    async sessions() {
      const found = await ids(SCRATCH_ROOT, new RegExp(`^${SCRATCH_ROOT}/([^/]+)/session\\.json$`))
      const summaries = await Promise.all(found.map(async (sessionId) => {
        const session = await readSession(sessionId).catch(() => null)
        return session ? summarize(session, await takesOf(sessionId).catch(() => []), await mediaOf(sessionId).catch(() => [])) : null
      }))
      return summaries.filter((item) => item !== null).sort((a, b) => b.updatedAt - a.updatedAt)
    },
    session: readSession,
    async create(session) {
      id(session.id, 'session id')
      return await files.serial(async () => {
        await writeDoc(sessionFile(session.id), session)
        return session
      })
    },
    async update(sessionId, apply, expectedRevision) {
      return await files.serial(async () => {
        const current = await requireSession(sessionId)
        if (expectedRevision !== undefined && current.revision !== expectedRevision) throw new ScratchConflictError(expectedRevision, current.revision)
        const next = apply(current)
        if (next === current) return current
        const saved = { ...next, id: current.id, revision: current.revision + 1, updatedAt: Math.max(Date.now(), current.updatedAt) }
        await writeDoc(sessionFile(sessionId), saved)
        return saved
      })
    },
    async run(sessionId) {
      const value = await files.readJson(runFile(id(sessionId, 'session id')), DOCUMENT_BYTES)
      return isObject(value) && typeof value.on === 'boolean' ? value as unknown as H3Run : null
    },
    async updateRun(sessionId, apply) {
      return await files.serial(async () => {
        const path = runFile(id(sessionId, 'session id'))
        const value = await files.readJson(path, DOCUMENT_BYTES)
        const current = isObject(value) && typeof value.on === 'boolean' ? value as unknown as H3Run : null
        const next = apply(current)
        if (next && next !== current) await writeDoc(path, next)
        return next
      })
    },
    async remove(sessionId) {
      await files.serial(async () => { await files.remove(scratchFolder(id(sessionId, 'session id')), true) })
    },

    media: mediaOf,
    mediaItem: (sessionId, mediaId) => readMediaDoc(sessionId, mediaId),
    async createMedia(sessionId, input) {
      const item: MediaItem = {
        id: input.id ?? uuidv7(), kind: input.kind, label: input.label, state: input.state ?? 'running', file: input.file ?? null, origin: input.origin, ...input.picture ? { picture: input.picture } : {}, createdAt: Date.now(), error: null,
      }
      await files.serial(async () => {
        await requireSession(sessionId)
        await writeDoc(mediaFile(sessionId, id(item.id, 'media id')), item)
      })
      return item
    },
    async mergeMediaPicture(sessionId, mediaId, patch) {
      return await files.serial(async () => {
        const item = await readMediaDoc(sessionId, mediaId)
        if (!item || item.kind !== 'picture') return false
        await writeDoc(mediaFile(sessionId, mediaId), { ...item, picture: mergeStored(mediaStored(item), patch) })
        return true
      })
    },
    async patchMedia(sessionId, mediaId, patch) {
      return await files.serial(async () => {
        const item = { ...await requireMedia(sessionId, mediaId), ...patch }
        await writeDoc(mediaFile(sessionId, mediaId), item)
        return item
      })
    },
    async saveMediaFile(sessionId, mediaId, content, file) {
      await requireMedia(sessionId, mediaId)
      const bytes = await writeBig(mediaData(sessionId, mediaId, file.ext), content, file.type)
      return await files.serial(async () => {
        const item: MediaItem = { ...await requireMedia(sessionId, mediaId), state: 'ready', error: null, file: { ...file, bytes } }
        await writeDoc(mediaFile(sessionId, mediaId), item)
        return item
      })
    },
    async saveMediaThumb(sessionId, mediaId, jpeg) {
      id(sessionId); id(mediaId)
      await files.writeBytes(mediaThumb(sessionId, mediaId), jpeg, 'image/jpeg', IMAGE_BYTES)
    },
    async readMediaFile(sessionId, mediaId) {
      const item = await readMediaDoc(sessionId, mediaId)
      if (!item?.file) return null
      const bytes = await files.store.read(mediaData(sessionId, mediaId, item.file.ext), BIG_BYTES)
      return bytes ? { item, bytes } : null
    },
    async openMediaFile(sessionId, mediaId) {
      const item = await readMediaDoc(sessionId, mediaId)
      if (!item?.file) return null
      const stream = await openFile(mediaData(sessionId, mediaId, item.file.ext))
      return stream ? { item, stream } : null
    },
    async removeMedia(sessionId, mediaId) {
      await files.serial(async () => { await files.remove(mediaFolder(id(sessionId), id(mediaId, 'media id')), true) })
    },

    takes: takesOf,
    take: readTake,
    async createTake(sessionId, input) {
      return await files.serial(async () => {
        await requireSession(sessionId)
        const number = (await takesOf(sessionId)).reduce((max, take) => Math.max(max, take.number), 0) + 1
        const now = Date.now()
        const take: ScratchTake = {
          ...input, rowId: input.rowId ?? null, number, createdAt: now, state: 'queued', error: null, recipe: null, timings: { queuedAt: now, startedAt: null, finishedAt: null },
          seconds: null, kept: false, judgement: null, files: { poster: false, last: false, sheet: false },
        }
        await writeDoc(takeFile(sessionId, id(take.id, 'take id')), take)
        return take
      })
    },
    async patchTake(sessionId, takeId, patch) {
      return await files.serial(async () => {
        const take = { ...await requireTake(sessionId, takeId), ...patch }
        await writeDoc(takeFile(sessionId, takeId), take)
        return take
      })
    },
    async saveTakeClip(sessionId, takeId, content) {
      await requireTake(sessionId, takeId)
      return await writeBig(takeClip(sessionId, takeId), content, 'video/mp4')
    },
    async saveTakeFile(sessionId, takeId, file, bytes) {
      const path = file === 'poster' ? takePoster(sessionId, takeId) : file === 'last' ? takeLast(sessionId, takeId) : takeSheet(sessionId, takeId)
      await files.serial(async () => {
        const take = await requireTake(sessionId, takeId)
        await files.writeBytes(path, bytes, file === 'poster' ? 'image/jpeg' : 'image/png', IMAGE_BYTES)
        await writeDoc(takeFile(sessionId, takeId), { ...take, files: { ...take.files, [file]: true } })
      })
    },
    async readTakeFile(sessionId, takeId, file) {
      id(sessionId); id(takeId)
      const path = file === 'clip' ? takeClip(sessionId, takeId) : file === 'poster' ? takePoster(sessionId, takeId) : file === 'last' ? takeLast(sessionId, takeId) : takeSheet(sessionId, takeId)
      return await files.store.read(path, file === 'clip' ? BIG_BYTES : IMAGE_BYTES)
    },
    openTakeClip: (sessionId, takeId) => openFile(takeClip(id(sessionId), id(takeId, 'take id'))),
    async removeTake(sessionId, takeId) {
      await files.serial(async () => {
        await files.remove(takeFolder(id(sessionId), id(takeId, 'take id')), true)
        // a deleted take must not stay on the stage
        const session = await readSession(sessionId)
        if (session?.selectedTakeId === takeId) await writeDoc(sessionFile(sessionId), { ...session, selectedTakeId: null, revision: session.revision + 1, updatedAt: Date.now() })
      })
    },

    async view(sessionId) {
      const session = await readSession(sessionId)
      if (!session) return null
      const [media, takes, run] = await Promise.all([mediaOf(sessionId), takesOf(sessionId), session.kind === 'test' ? store.run(sessionId).catch(() => null) : null])
      return { session, media, takes, run } satisfies Omit<ScratchView, 'jobs'>
    },

    stat: async (path) => files.store.stat ? await files.store.stat(path) : (await files.store.list(path)).find((file) => file.path === path) ?? null,
    open: openFile,
  }
  return store
}

/** Bound to whichever workspace is open (or, captured, to the one open at that moment). */
export function createScratchStore(source: FileStore | (() => FileStore) = activeFileStore): ScratchStore {
  const bound = () => typeof source === 'function' ? source() : source
  const capture = (): ScratchStore => createScratchStore(bound())
  // every call binds to the workspace open then; the store holds no state beyond the FileStore's own queue
  return new Proxy({} as ScratchStore, {
    get(_target, name) {
      // a store is returned from async functions: it must not look like a promise
      if (typeof name === 'symbol' || name === 'then') return undefined
      if (name === 'capture') return capture
      if (name === 'key') return bound().key
      if (name === 'source') return bound()
      return (...args: unknown[]) => (createBoundStore(bound(), capture) as unknown as Record<string, (...values: unknown[]) => unknown>)[name]!(...args)
    },
  })
}

export const scratchStore = createScratchStore()
