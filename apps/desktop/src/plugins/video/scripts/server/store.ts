import { uuidv7 } from '~/lib/ids'
import type { JournalEntry } from '~/lib/journal/types'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import { appendJournal as appendJournalFile } from '~/server/journal'
import { processSingleton } from '~/server/process-singleton'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { activeFileStore } from '~/server/workspaces/session'
import {
  indexFile, ITEM_SIDES, itemFile, itemFolder, itemRecordFile, itemSideFile, journalFile, poolFolder, SCRIPTS_ROOT, sessionFile, sessionFolder, type ItemSide,
} from '../contracts/storage'
import type { JobSetups, MediaFacts, ScriptsItem, ScriptsSession, ScriptsSummary } from '../contracts/types'
import { followLoraStrengths } from '~/lib/image-inference/loras'

const DOCUMENT_BYTES = desktopBootstrap.storage.documentReadBytes
const IMAGE_BYTES = desktopBootstrap.storage.binaryReadBytes
/** The most one clip or audio file may weigh. */
const BIG_BYTES = 8 * 1024 ** 3
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i
const EXT = /^[a-z0-9]{1,8}$/
/** How long the list of session folders found by a scan is trusted (creating and deleting through the store keep it right in between). */
const SESSION_SCAN_MS = 30_000

/** A side file's content type and the most it may weigh: a picture, or a take's saved latent. */
const sideType = (side: ItemSide) => side.endsWith('.png') ? 'image/png' : side.endsWith('.safetensors') ? 'application/octet-stream' : 'image/jpeg'
const sideBytes = (side: ItemSide) => side === 'latent.safetensors' ? BIG_BYTES : IMAGE_BYTES

const id = (value: string, what = 'id') => {
  if (!UUID.test(value)) throw new Error(`Invalid ${what}.`)
  return value
}
const revisionNumber = (value: number) => {
  if (!Number.isInteger(value) || value < 0) throw new Error('Invalid revision.')
  return value
}
const sideName = (value: string): ItemSide => {
  if (!(ITEM_SIDES as readonly string[]).includes(value)) throw new Error('Invalid file name.')
  return value as ItemSide
}
const isObject = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)

/** A write that names a revision older than the session's (someone else changed it first). */
export class ScriptsConflictError extends Error {
  constructor(readonly expected: number, readonly actual: number) {
    super('This script changed while you were editing it. Reload it and try again.')
    this.name = 'ScriptsConflictError'
  }
}

export type ScriptsStore = {
  capture(): ScriptsStore
  sessions(): Promise<ScriptsSummary[]>
  session(id: string): Promise<ScriptsSession | null>
  create(session: ScriptsSession): Promise<ScriptsSession>
  update(id: string, apply: (session: ScriptsSession) => ScriptsSession, expectedRevision?: number): Promise<ScriptsSession>
  remove(id: string): Promise<void>
  items(id: string): Promise<ScriptsItem[]>
  item(id: string, itemId: string): Promise<ScriptsItem | null>
  createItem(id: string, input: Pick<ScriptsItem, 'kind' | 'label'> & Partial<Omit<ScriptsItem, 'kind' | 'label'>>): Promise<ScriptsItem>
  updateItem(id: string, itemId: string, apply: (item: ScriptsItem) => ScriptsItem): Promise<ScriptsItem>
  saveItemMedia(id: string, itemId: string, bytes: Uint8Array, media: Omit<MediaFacts, 'bytes'>, options?: { newRev?: boolean }): Promise<ScriptsItem>
  saveItemSide(id: string, itemId: string, rev: number, side: ItemSide, bytes: Uint8Array): Promise<void>
  readItemMedia(id: string, itemId: string, rev?: number): Promise<Uint8Array | null>
  readItemSide(id: string, itemId: string, rev: number, side: ItemSide): Promise<Uint8Array | null>
  removeItem(id: string, itemId: string): Promise<void>
  stat(path: string): Promise<{ size: number } | null>
  open(path: string, range?: { start: number; end: number }): Promise<ReadableStream<Uint8Array> | null>
  appendJournal(id: string, entry: JournalEntry): Promise<void>
}

// ---- State shared by every copy of this module (a hot reload keeps it) ---------------------------------

const knownSessions = processSingleton('scripts.sessions', () => new Map<string, { ids: Set<string>; at: number }>())

/** What the pool index keeps: the items, newest first. */
function parseIndex(value: unknown): ScriptsItem[] | null {
  if (!isObject(value) || value.schemaVersion !== 1 || !Array.isArray(value.items)) return null
  for (const item of value.items) if (!isObject(item) || typeof item.id !== 'string') return null
  return value.items as ScriptsItem[]
}

const newestFirst = (a: ScriptsItem, b: ScriptsItem) => b.createdAt - a.createdAt || (a.id < b.id ? 1 : -1)

/** The poster of the list: the newest chosen take, else the newest drawing that has a picture. */
function posterOf(session: ScriptsSession, items: readonly ScriptsItem[]): ScriptsSummary['poster'] {
  const byId = new Map(items.map((item) => [item.id, item]))
  const chosen = session.shots.map((shot) => shot.chosenTake ? byId.get(shot.chosenTake) ?? null : null).filter((item): item is ScriptsItem => item !== null && item.media !== null)
  const best = chosen.sort(newestFirst)[0] ?? items.filter((item) => item.kind === 'drawing' && item.media).sort(newestFirst)[0]
  return best ? { item: best.id, rev: best.rev } : null
}

function createBoundStore(source: FileStore, capture: () => ScriptsStore): ScriptsStore {
  const files = createFiles(source)
  const encoder = new TextEncoder()

  async function readDoc<T extends { id: string }>(path: string, expected: string, what: string, shape: (value: Record<string, unknown>) => boolean): Promise<T | null> {
    const value = await files.readJson(path, DOCUMENT_BYTES)
    if (value === null) return null
    if (!isObject(value) || value.id !== expected || !shape(value)) throw new Error(`The ${what} does not match its folder.`)
    return value as unknown as T
  }
  const writeDoc = (path: string, value: unknown) => files.writeJson(path, value, DOCUMENT_BYTES)

  async function writeBig(path: string, bytes: Uint8Array, type: string): Promise<number> {
    if (bytes.byteLength > BIG_BYTES) throw new Error('The file is too large.')
    if (!files.store.writeFrom) { await files.writeBytes(path, bytes, type, BIG_BYTES); return bytes.byteLength }
    return await files.store.writeFrom(path, new Blob([bytes as BlobPart]).stream(), type, BIG_BYTES)
  }
  const openFile = async (path: string, range?: { start: number; end: number }) => {
    if (files.store.openRead) return await files.store.openRead(path, range)
    const bytes = await files.store.read(path, BIG_BYTES)
    if (!bytes) return null
    return new Blob([(range ? bytes.slice(range.start, range.end + 1) : bytes) as BlobPart]).stream()
  }
  const statFile = async (path: string) => files.store.stat ? await files.store.stat(path) : (await files.store.list(path)).find((file) => file.path === path) ?? null

  // ---- sessions --------------------------------------------------------------------------
  const readSession = async (sessionId: string) => {
    const session = await readDoc<ScriptsSession>(sessionFile(id(sessionId, 'session id')), sessionId, 'script', (value) => typeof value.name === 'string' && Array.isArray(value.entities))
    if (!session) return session
    // one-time, each level marking itself: a stored picture LoRA strength of exactly 1 was the old hard default, so it follows the page
    const levels = (setups: JobSetups | undefined): JobSetups | undefined => setups && Object.fromEntries(Object.entries(setups).map(([job, level]) => [job, level ? followLoraStrengths(level) : level]))
    const upgraded = { ...session, settings: { ...session.settings, pictures: levels(session.settings.pictures) }, entities: session.entities.map((entity) => entity.pictures ? { ...entity, pictures: levels(entity.pictures) } : entity) }
    if (session.settings.videoLorasFollowPages) return upgraded
    // one-time: a stored H3 LoRA strength of exactly 1 was the old hard default, so it now follows the LoRA's page (null)
    const video = upgraded.settings.video
    return { ...upgraded, settings: { ...upgraded.settings, videoLorasFollowPages: true as const, ...video ? { video: { ...video, loras: video.loras.map((lora) => lora.strength === 1 ? { ...lora, strength: null } : lora) } } : {} } }
  }
  async function requireSession(sessionId: string): Promise<ScriptsSession> {
    const session = await readSession(sessionId)
    if (!session) throw new Error('This script no longer exists.')
    return session
  }
  const sessionExists = async (sessionId: string) => (await statFile(sessionFile(sessionId))) !== null

  /** The ids of the session folders: found by scanning the scripts folder, at most every `SESSION_SCAN_MS`. */
  async function sessionIds(): Promise<string[]> {
    const cached = knownSessions.get(source.key)
    if (cached && Date.now() - cached.at < SESSION_SCAN_MS) return [...cached.ids]
    const found = new Set<string>()
    const pattern = new RegExp(`^${SCRIPTS_ROOT}/([^/]+)/session\\.json$`)
    for (const file of await files.list(SCRIPTS_ROOT)) {
      const match = pattern.exec(file.path)
      if (match && UUID.test(match[1]!)) found.add(match[1]!)
    }
    // a session made while the scan ran is in the cache already; one deleted meanwhile reads as gone
    for (const sessionId of knownSessions.get(source.key)?.ids ?? []) found.add(sessionId)
    knownSessions.set(source.key, { ids: found, at: Date.now() })
    return [...found]
  }
  const remember = (sessionId: string) => { knownSessions.get(source.key)?.ids.add(sessionId) }
  const forget = (sessionId: string) => { knownSessions.get(source.key)?.ids.delete(sessionId) }

  // ---- items and the pool index -----------------------------------------------------------
  async function readItemDoc(sessionId: string, itemId: string): Promise<ScriptsItem | null> {
    return await readDoc<ScriptsItem>(itemRecordFile(id(sessionId, 'session id'), id(itemId, 'item id')), itemId, 'item', (value) => typeof value.kind === 'string' && typeof value.rev === 'number')
  }
  async function requireItem(sessionId: string, itemId: string): Promise<ScriptsItem> {
    const item = await readItemDoc(sessionId, itemId)
    if (!item) throw new Error('This item no longer exists.')
    return item
  }

  /** The pool index, null when it is missing or damaged. */
  async function readIndexFile(sessionId: string): Promise<ScriptsItem[] | null> {
    try { return parseIndex(await files.readJson(indexFile(sessionId), DOCUMENT_BYTES)) } catch { return null }
  }
  const writeIndex = (sessionId: string, items: ScriptsItem[]) =>
    files.writeBytes(indexFile(sessionId), encoder.encode(JSON.stringify({ schemaVersion: 1, items })), 'application/json', DOCUMENT_BYTES)

  /** Builds the index again from the item folders and writes it (the caller holds the queue). A session that is gone gets none. */
  async function rebuildIndex(sessionId: string): Promise<ScriptsItem[]> {
    const pattern = new RegExp(`^${SCRIPTS_ROOT}/${sessionId}/pool/([^/]+)/item\\.json$`)
    const ids: string[] = []
    for (const file of await files.list(poolFolder(sessionId).replace(/\/$/, ''))) {
      const match = pattern.exec(file.path)
      if (match && UUID.test(match[1]!)) ids.push(match[1]!)
    }
    const items: ScriptsItem[] = []
    for (let from = 0; from < ids.length; from += 16) {
      const batch = await Promise.all(ids.slice(from, from + 16).map((itemId) => readItemDoc(sessionId, itemId).catch(() => null)))
      for (const item of batch) if (item) items.push(item)
    }
    items.sort(newestFirst)
    if (await sessionExists(sessionId)) await writeIndex(sessionId, items)
    return items
  }

  /** The index entries; a missing or damaged index is rebuilt through the queue. */
  async function loadIndex(sessionId: string): Promise<ScriptsItem[]> {
    id(sessionId, 'session id')
    return await readIndexFile(sessionId) ?? await files.serial(async () => await readIndexFile(sessionId) ?? await rebuildIndex(sessionId))
  }

  /** Puts an item in the index, newest first (the caller holds the queue and has written item.json). */
  async function putEntry(sessionId: string, item: ScriptsItem) {
    if (!await sessionExists(sessionId)) return
    const items = await readIndexFile(sessionId) ?? await rebuildIndex(sessionId)
    const at = items.findIndex((other) => other.id === item.id)
    if (at >= 0) items[at] = item
    else items.push(item)
    await writeIndex(sessionId, items.sort(newestFirst))
  }
  async function dropEntry(sessionId: string, itemId: string) {
    if (!await sessionExists(sessionId)) return
    const items = await readIndexFile(sessionId)
    if (!items) return
    const kept = items.filter((item) => item.id !== itemId)
    if (kept.length !== items.length) await writeIndex(sessionId, kept)
  }

  /** Writes an item's record and its index entry (the caller holds the queue). */
  async function commitItem(sessionId: string, item: ScriptsItem): Promise<ScriptsItem> {
    await writeDoc(itemRecordFile(sessionId, item.id), item)
    await putEntry(sessionId, item)
    return item
  }

  /** Where an item's media is at a revision (its current one by default); null when it has none. */
  async function mediaPathOf(sessionId: string, itemId: string, rev?: number): Promise<string | null> {
    const item = await readItemDoc(sessionId, itemId)
    if (!item?.media) return null
    const wanted = revisionNumber(rev ?? item.rev)
    if (wanted === item.rev) return itemFile(sessionId, itemId, wanted, item.media.ext)
    const prefix = `${itemFolder(sessionId, itemId)}r${wanted}.`
    const found = (await files.list(itemFolder(sessionId, itemId).replace(/\/$/, ''))).find((file) => file.path.startsWith(prefix) && EXT.test(file.path.slice(prefix.length)))
    return found ? found.path : null
  }

  const store: ScriptsStore = {
    capture: () => capture(),

    async sessions() {
      const found = await sessionIds()
      const summaries = await Promise.all(found.map(async (sessionId): Promise<ScriptsSummary | null> => {
        const session = await readSession(sessionId).catch(() => null)
        if (!session) return null
        const items = await readIndexFile(sessionId) ?? []
        return { id: session.id, name: session.name, scenes: session.scenes.length, shots: session.shots.length, poster: posterOf(session, items), updatedAt: session.updatedAt }
      }))
      return summaries.filter((item): item is ScriptsSummary => item !== null).sort((a, b) => b.updatedAt - a.updatedAt)
    },
    session: readSession,
    async create(session) {
      id(session.id, 'session id')
      const created = await files.serial(async () => {
        if (await sessionExists(session.id)) throw new Error('A script with that id exists already.')
        await writeDoc(sessionFile(session.id), session)
        await writeIndex(session.id, [])
        return session
      })
      remember(session.id)
      return created
    },
    async update(sessionId, apply, expectedRevision) {
      return await files.serial(async () => {
        const current = await requireSession(sessionId)
        if (expectedRevision !== undefined && current.revision !== expectedRevision) throw new ScriptsConflictError(expectedRevision, current.revision)
        const next = apply(current)
        if (next === current) return current
        const saved = { ...next, id: current.id, revision: current.revision + 1, updatedAt: Math.max(Date.now(), current.updatedAt) }
        await writeDoc(sessionFile(sessionId), saved)
        return saved
      })
    },
    async remove(sessionId) {
      await files.serial(async () => { await files.remove(sessionFolder(id(sessionId, 'session id')), true) })
      forget(sessionId)
    },

    async items(sessionId) {
      return await loadIndex(sessionId)
    },
    item: readItemDoc,
    async createItem(sessionId, input) {
      id(sessionId, 'session id')
      const now = Date.now()
      const itemId = id(input.id ?? uuidv7(now), 'item id')
      const item: ScriptsItem = {
        id: itemId, kind: input.kind, state: input.state ?? 'queued', label: input.label.trim() || 'Untitled', rev: input.rev ?? 0, error: input.error ?? null,
        media: input.media ?? null,
        for: input.for ?? { entity: null, appearance: null, drawing: null, view: null, shot: null, role: null },
        recipe: input.recipe ?? null, inputs: input.inputs ?? [], key: input.key ?? null,
        ...(input.basis ? { basis: input.basis } : {}), ...(input.finish ? { finish: input.finish } : {}), createdAt: now, updatedAt: now,
      }
      await files.serial(async () => {
        if (!await sessionExists(sessionId)) throw new Error('This script no longer exists.')
        await commitItem(sessionId, item)
      })
      return item
    },
    async updateItem(sessionId, itemId, apply) {
      return await files.serial(async () => {
        const current = await requireItem(sessionId, itemId)
        const next = apply(current)
        if (next === current) return current
        return await commitItem(sessionId, { ...next, id: current.id, createdAt: current.createdAt, updatedAt: Math.max(Date.now(), current.updatedAt) })
      })
    },
    async saveItemMedia(sessionId, itemId, bytes, media, options = {}) {
      id(sessionId, 'session id')
      const current = await requireItem(sessionId, itemId)
      const ext = media.ext.toLowerCase()
      if (!EXT.test(ext)) throw new Error('Invalid media type.')
      // a run again keeps the old revision's file beside the new one
      const rev = options.newRev ? current.rev + 1 : current.rev
      const path = itemFile(sessionId, itemId, rev, ext)
      const size = await writeBig(path, bytes, media.contentType)
      const oldPath = current.media && rev === current.rev && current.media.ext !== ext ? itemFile(sessionId, itemId, rev, current.media.ext) : null
      const saved = await files.serial(async () => {
        const latest = await readItemDoc(sessionId, itemId)
        if (!latest) {
          await files.remove(path).catch(() => 0)
          throw new Error('This item no longer exists.')
        }
        return await commitItem(sessionId, {
          ...latest, rev, state: 'ready', error: null, media: { ...media, ext, bytes: size } satisfies MediaFacts, updatedAt: Math.max(Date.now(), latest.updatedAt),
        })
      })
      if (oldPath) await files.remove(oldPath).catch(() => 0)
      return saved
    },
    async saveItemSide(sessionId, itemId, rev, side, bytes) {
      id(sessionId, 'session id'); id(itemId, 'item id')
      const name = sideName(side)
      await requireItem(sessionId, itemId)
      await files.writeBytes(itemSideFile(sessionId, itemId, revisionNumber(rev), name), bytes, sideType(name), sideBytes(name))
    },
    async readItemMedia(sessionId, itemId, rev) {
      const path = await mediaPathOf(sessionId, itemId, rev)
      return path ? await files.store.read(path, BIG_BYTES) : null
    },
    async readItemSide(sessionId, itemId, rev, side) {
      id(sessionId, 'session id'); id(itemId, 'item id')
      const name = sideName(side)
      return await files.store.read(itemSideFile(sessionId, itemId, revisionNumber(rev), name), sideBytes(name))
    },
    async removeItem(sessionId, itemId) {
      await files.serial(async () => {
        await files.remove(itemFolder(id(sessionId, 'session id'), id(itemId, 'item id')), true)
        await dropEntry(sessionId, itemId)
      })
    },

    appendJournal: (sessionId, entry) => appendJournalFile(files, journalFile(id(sessionId, 'session id')), entry),
    stat: statFile,
    open: openFile,
  }
  return store
}

/** Bound to whichever workspace is open (or, captured, to the one open at that moment). */
export function createScriptsStore(source: FileStore | (() => FileStore) = activeFileStore): ScriptsStore {
  const bound = () => typeof source === 'function' ? source() : source
  const capture = (): ScriptsStore => createScriptsStore(bound())
  // every call binds to the workspace open then; the store holds no state beyond the FileStore's own queue
  return new Proxy({} as ScriptsStore, {
    get(_target, name) {
      // a store is returned from async functions: it must not look like a promise
      if (typeof name === 'symbol' || name === 'then') return undefined
      if (name === 'capture') return capture
      return (...args: unknown[]) => (createBoundStore(bound(), capture) as unknown as Record<string, (...values: unknown[]) => unknown>)[name]!(...args)
    },
  })
}

export const scriptsStore: ScriptsStore = createScriptsStore()
