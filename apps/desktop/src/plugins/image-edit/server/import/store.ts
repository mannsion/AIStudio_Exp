import * as v from 'valibot'
import { uuidv7 } from '~/lib/ids'
import type { PictureRef, StoredPicture } from '~/lib/pictures/types'
import type { AppPolicies } from '~/lib/policies/schema'
import { desktopBootstrap } from '~/lib/policies/bootstrap'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import { thumbnail, thumbnailCache } from '~/server/image-runs/thumbnail'
import { registerPictureAdapter } from '~/server/pictures'
import type { PictureAdapter } from '~/server/pictures/types'
import { readPolicies } from '~/server/policies/store'
import { processSingleton } from '~/server/process-singleton'
import { createFiles, type FileStore } from '~/server/storage/file-store'
import { activeFileStore } from '~/server/workspaces/session'
import {
  IMPORT_INDEX, IMPORT_PICTURE_PATH, IMPORT_RECORD_PATH, IMPORT_ROOT, IMPORT_SOURCE, importFolder, importIdSchema, importPictureFile, importRecordFile,
  parseImported, parseImportIndex, type ImportAdded, type ImportedPicture, type ImportStatus, type ImportSummary, type ImportUpload,
} from '../../contracts/import'
import { importMetadata, importRef, newestFirst, summarizeImport } from '../../domain/import'

/**
 * The imported pictures of the open workspace (contracts/import.ts for the files). Every change is one serialized
 * read-modify-write through the store's one write queue (`createFiles(...).serial`). The gallery's catalog (index.json)
 * is kept in memory per workspace and written a moment after the last change, so importing a thousand pictures does not
 * rewrite a growing file thousands of times; it is rebuilt from the records when it is missing or does not match them.
 * The `import` picture adapter is registered below, so vision and the judge (and drags and copies) reach these pictures
 * through the picture registry like any other plugin's.
 */
export type ImportStore = {
  /** Bound to the workspace open now (and these policies) for work that outlives the request: a queue. */
  capture(policies?: AppPolicies): Promise<ImportStore>
  /** The workspace store this store writes to (its FileStore key), to scope queues and caches. */
  readonly key: string
  /** The workspace's files (what vision is given to write beside the picture). */
  readonly files: FileStore

  /** Every picture, newest first. */
  list(): Promise<ImportSummary[]>
  get(id: string): Promise<ImportedPicture | null>
  /** Checks the PNG against the policy limits, skips a duplicate (same SHA-256), else saves the picture as `pending`. */
  add(png: Uint8Array, upload: ImportUpload): Promise<ImportAdded>
  /** Sets the status (and the error that goes with `failed`); null when the picture is gone. */
  setStatus(id: string, status: ImportStatus, error?: string | null): Promise<ImportedPicture | null>
  /** Merges into the record's `picture` block (never its origin); false when the picture is gone. */
  patch(id: string, patch: Partial<StoredPicture>): Promise<boolean>
  /** Failed pictures go back to `pending`; answers the ids that did. */
  retry(ids: readonly string[]): Promise<string[]>
  /** Removes pictures and their files (the caller stops their work first); answers how many went. */
  remove(ids: readonly string[]): Promise<number>
  readImage(id: string): Promise<Uint8Array | null>
  /** A thumbnail covering `edge` pixels, made from the picture and kept in memory. */
  thumbnail(id: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null>
  /** Pictures still `pending`, oldest first (a restart's leftovers, or work waiting its turn). */
  pending(): Promise<string[]>
  /** Writes the catalog now (it is written a moment after a change otherwise). */
  flush(): Promise<void>
}

export type ImportStoreOptions = {
  /** How long after a change the catalog is written; 0 writes it with the change (tests). */
  flushMs?: number
}

const FLUSH_MS = 300

type Catalog = {
  summaries: Map<string, ImportSummary>
  timer: ReturnType<typeof setTimeout> | null
  /** Writes the catalog through its store's queue; set by whoever changed it last. */
  write: () => Promise<void>
}
/** One catalog per workspace store for the whole process (a hot reload makes new code, never a second catalog). */
const catalogs = processSingleton('import.catalogs', () => new Map<string, Catalog>())

function createBoundImportStore(source: FileStore, policies: AppPolicies, options: ImportStoreOptions = {}) {
  const flushMs = options.flushMs ?? FLUSH_MS
  const files = () => createFiles(source)
  const key = `${source.key}\n${source.incarnation ?? ''}`
  const documentBytes = desktopBootstrap.storage.documentReadBytes
  const recordBytes = policies.storage.sessionBytes
  const indexBytes = policies.storage.indexBytes
  const limits = policies.import

  async function readRecord(id: string): Promise<ImportedPicture | null> {
    v.parse(importIdSchema, id)
    const value = await files().readJson(importRecordFile(id), documentBytes)
    if (!value) return null
    const record = parseImported(value)
    if (record.id !== id) throw new Error('Picture identity does not match its folder.')
    return record
  }

  /** Writes the catalog (inside the queue). */
  async function writeCatalog(catalog: Catalog, bytes = indexBytes) {
    const pictures = [...catalog.summaries.values()].sort(newestFirst)
    await files().writeJson(IMPORT_INDEX, { schemaVersion: 1, kind: 'import-index', pictures }, bytes)
  }

  /** The catalog changed: it is written after `flushMs` (inside the queue), or now when that is 0. */
  async function changed(catalog: Catalog) {
    catalog.write = () => files().serial(() => writeCatalog(catalog))
    if (flushMs <= 0) { await writeCatalog(catalog); return }
    if (catalog.timer) return
    catalog.timer = setTimeout(() => {
      catalog.timer = null
      // the workspace may have closed meanwhile: its pictures are fine without the catalog (rebuilt on the next open)
      void catalog.write().catch(() => {})
    }, flushMs)
  }

  /** The workspace's catalog; read (or rebuilt from the records) the first time. Inside the queue. */
  async function loadCatalog(): Promise<Catalog> {
    const cached = catalogs.get(key)
    if (cached) return cached
    let listed: ImportSummary[] | null = null
    try {
      const raw = await files().readJson(IMPORT_INDEX, documentBytes)
      if (raw) listed = parseImportIndex(raw).pictures
    } catch { /* unreadable: rebuilt below */ }
    const ids = new Set<string>()
    for (const file of await files().list(IMPORT_ROOT)) {
      const match = IMPORT_RECORD_PATH.exec(file.path)
      if (match && v.is(importIdSchema, match[1])) ids.add(match[1]!)
    }
    const matches = listed !== null && listed.length === ids.size && listed.every((item) => ids.has(item.id))
    const summaries = new Map<string, ImportSummary>()
    if (matches) for (const item of listed!) summaries.set(item.id, item)
    else for (const id of ids) {
      const record = await readRecord(id).catch(() => null)
      if (record) summaries.set(id, summarizeImport(record))
    }
    const catalog: Catalog = { summaries, timer: null, write: async () => {} }
    catalogs.set(key, catalog)
    if (!matches && (summaries.size || listed)) await changed(catalog)
    return catalog
  }

  const inQueue = <T>(work: (catalog: Catalog) => Promise<T>) => files().serial(async () => work(await loadCatalog()))

  async function save(catalog: Catalog, record: ImportedPicture) {
    await files().writeJson(importRecordFile(record.id), record, recordBytes)
    catalog.summaries.set(record.id, summarizeImport(record))
    await changed(catalog)
  }

  function checkPng(png: Uint8Array) {
    if (!isCompletePng(png)) throw new Error('The file is not a valid PNG image.')
    if (png.byteLength > limits.maxBytes) throw new Error(`The picture is larger than the ${Math.floor(limits.maxBytes / 1_000_000)} MB limit.`)
    const size = pngSize(png)
    if (!(size.width > 0 && size.height > 0)) throw new Error('The picture has no size.')
    if (Math.max(size.width, size.height) > limits.maxEdge) throw new Error(`The picture is longer than ${limits.maxEdge} px on a side.`)
    return size
  }

  return {
    list: async (): Promise<ImportSummary[]> => {
      const catalog = catalogs.get(key) ?? await files().serial(loadCatalog)
      return [...catalog.summaries.values()].sort(newestFirst)
    },
    get: (id: string) => readRecord(id),
    add: (png: Uint8Array, upload: ImportUpload) => inQueue(async (catalog): Promise<ImportAdded> => {
      const size = checkPng(png)
      const duplicate = [...catalog.summaries.values()].find((item) => item.sha256 === upload.sha256)
      if (duplicate) return { status: 'duplicate', picture: duplicate }
      const now = Date.now()
      const record: ImportedPicture = {
        schemaVersion: 1, kind: 'import', id: uuidv7(now), name: upload.name, folder: upload.folder, status: 'pending', error: null,
        picture: {
          origin: {
            by: 'imported', filename: upload.name, folder: upload.folder, format: upload.format, bytes: upload.bytes, width: upload.width, height: upload.height,
            sha256: upload.sha256, importedAt: now, taken: upload.taken, camera: upload.camera,
          },
          lineage: [],
        },
        width: size.width, height: size.height, bytes: png.byteLength, createdAt: now, updatedAt: now,
      }
      try {
        await files().writeBytes(importPictureFile(record.id), png, 'image/png', limits.maxBytes)
        await save(catalog, record)
      } catch (error) {
        catalog.summaries.delete(record.id)
        await files().remove(importFolder(record.id), true).catch(() => {})
        throw error
      }
      return { status: 'added', picture: catalog.summaries.get(record.id)! }
    }),
    setStatus: (id: string, status: ImportStatus, error: string | null = null) => inQueue(async (catalog) => {
      const record = await readRecord(id)
      if (!record) return null
      const next: ImportedPicture = { ...record, status, error: status === 'failed' ? error ?? 'The import failed.' : null, updatedAt: Date.now() }
      await save(catalog, next)
      return next
    }),
    patch: (id: string, patch: Partial<StoredPicture>) => inQueue(async (catalog) => {
      const record = await readRecord(id)
      if (!record) return false
      // what an import is and where it came from never changes
      await save(catalog, { ...record, picture: { ...record.picture, ...patch, origin: record.picture.origin }, updatedAt: Date.now() })
      return true
    }),
    retry: (ids: readonly string[]) => inQueue(async (catalog) => {
      const again: string[] = []
      for (const id of ids) {
        const record = await readRecord(id).catch(() => null)
        if (record?.status !== 'failed') continue
        await save(catalog, { ...record, status: 'pending', error: null, updatedAt: Date.now() })
        again.push(id)
      }
      return again
    }),
    remove: (ids: readonly string[]) => inQueue(async (catalog) => {
      let removed = 0
      for (const id of ids) {
        v.parse(importIdSchema, id)
        const files_ = await files().remove(importFolder(id), true)
        if (catalog.summaries.delete(id) || files_) removed++
      }
      if (removed) await changed(catalog)
      return removed
    }),
    readImage: async (id: string): Promise<Uint8Array | null> => {
      v.parse(importIdSchema, id)
      const bytes = await files().readBytes(importPictureFile(id), desktopBootstrap.storage.binaryReadBytes)
      if (bytes && !isCompletePng(bytes)) throw new Error('The image is damaged or was changed outside AIStudio.')
      return bytes
    },
    thumbnail: async (id: string, edge: number): Promise<{ bytes: Uint8Array; type: string } | null> => {
      v.parse(importIdSchema, id)
      const { edges, quality, cacheBytes } = policies.ui.gallery.thumbnails
      const size = edges.find((value) => value >= edge) ?? edges.at(-1)!
      const read = async () => {
        const bytes = await files().readBytes(importPictureFile(id), desktopBootstrap.storage.binaryReadBytes)
        return bytes && isCompletePng(bytes) ? bytes : null
      }
      return thumbnailCache.get(`${key}\n${id}@${size}`, cacheBytes, read, (image) => thumbnail(image, size, quality) ?? { bytes: image, type: 'image/png' })
    },
    pending: async (): Promise<string[]> => {
      const catalog = catalogs.get(key) ?? await files().serial(loadCatalog)
      return [...catalog.summaries.values()].filter((item) => item.status === 'pending').sort((a, b) => a.id < b.id ? -1 : 1).map((item) => item.id)
    },
    flush: () => files().serial(async () => {
      const catalog = await loadCatalog()
      if (catalog.timer) { clearTimeout(catalog.timer); catalog.timer = null }
      await writeCatalog(catalog)
    }),
  }
}

type Bound = ReturnType<typeof createBoundImportStore>

/** Bound to whichever workspace is open (or, captured, to the one open when the work began) and one policy snapshot. */
export function createImportStore(source: FileStore | (() => FileStore) = activeFileStore, policies: () => Promise<AppPolicies> = readPolicies, options: ImportStoreOptions = {}): ImportStore {
  const workspace = () => typeof source === 'function' ? source() : source
  const call = <K extends keyof Bound>(name: K) =>
    (async (...args: unknown[]) => (createBoundImportStore(workspace(), await policies(), options)[name] as (...values: unknown[]) => unknown)(...args)) as Bound[K]
  return {
    async capture(captured?: AppPolicies) {
      const snapshot = structuredClone(captured ?? await policies())
      return createImportStore(workspace(), async () => snapshot, options)
    },
    get key() { return workspace().key },
    get files() { return workspace() },
    list: call('list'), get: call('get'), add: call('add'), setStatus: call('setStatus'), patch: call('patch'), retry: call('retry'),
    remove: call('remove'), readImage: call('readImage'), thumbnail: call('thumbnail'), pending: call('pending'), flush: call('flush'),
  }
}

export const importStore = createImportStore()

// ---- The `import` picture adapter ----------------------------------------------------------------------------------

const boundTo = async (store: FileStore) => createBoundImportStore(store, await readPolicies())

export const importPictureAdapter: PictureAdapter = {
  source: IMPORT_SOURCE,
  plugin: 'image-edit',
  prefixes: [`${IMPORT_ROOT}/`],
  refOf(path: string): PictureRef | null {
    const id = IMPORT_PICTURE_PATH.exec(path)?.[1]
    return id && v.is(importIdSchema, id) ? importRef(id) : null
  },
  pathOf: (ref: PictureRef) => ref.source === IMPORT_SOURCE && v.is(importIdSchema, ref.ref) ? importPictureFile(ref.ref) : null,
  async metadata(store, ref) {
    if (ref.source !== IMPORT_SOURCE || !v.is(importIdSchema, ref.ref)) return null
    const record = await (await boundTo(store)).get(ref.ref).catch(() => null)
    return record ? importMetadata(record) : null
  },
  async update(store, ref, patch) {
    if (ref.source !== IMPORT_SOURCE || !v.is(importIdSchema, ref.ref)) return false
    return (await boundTo(store)).patch(ref.ref, patch)
  },
}

registerPictureAdapter(importPictureAdapter)
