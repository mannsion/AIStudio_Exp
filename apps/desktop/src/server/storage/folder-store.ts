import { lstat, mkdir, readdir, readFile, realpath, rm, rename } from 'node:fs/promises'
import { extname, join, posix } from 'node:path'
import { missingFile, writeAtomicFile } from '../persistence/atomic-json'
import { cleanStorePath, commitStaged, stageAtomic, streamFile } from './file-store'
import type { FileChange, FileStore, StoredFile } from './file-store'

/** The folder store's own bookkeeping folder at its root (revision, journal); never listed or addressable. */
export const STORE_META = '.aistudio'

export type FolderStoreOptions = {
  /** The store's id in change events ('global' or a workspace id). */
  id: string
  /** Store-relative prefixes (`private/`) whose files are created 0600. */
  privatePrefixes?: readonly string[]
  incarnation?: string
  /** Container mount of the host filesystem: the fs path of host path P is `<prefix>/P`. */
  hostPrefix?: string | null
  /** Called after every mutation with the store-relative paths it changed. */
  onChange?: (paths: string[]) => void
}

export type FolderStore = FileStore & {
  readonly id: string
  /** The host path of the folder. */
  readonly root: string
  readonly revision: () => Promise<number>
  readonly stat: (path: string) => Promise<StoredFile | null>
  /** Listen to this store's mutations (own writes and `external` ones). */
  onChange(listener: (paths: string[]) => void): () => void
  /** A change made outside the store (the watcher): bumps the revision and emits the paths. */
  external(paths: string[]): Promise<void>
  /** Whether the store itself wrote this path (or something under it) in the last second (the watcher ignores those). */
  isOwnWrite(path: string): boolean
}

const TYPES: Record<string, string> = {
  png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', webp: 'image/webp', json: 'application/json', md: 'text/markdown',
  txt: 'text/plain', mp4: 'video/mp4', webm: 'video/webm', mov: 'video/quicktime',
}
const OWN_WRITE_MS = 1000
const JOURNAL = `${STORE_META}/journal.json`
const REVISION = `${STORE_META}/revision`

export function typeOfPath(path: string): string {
  return TYPES[extname(path).slice(1).toLowerCase()] ?? 'application/octet-stream'
}

type Journal = { version: 1; ops: { path: string; temp?: string }[] }

/**
 * A FileStore on a plain folder: atomic writes (temp + rename), a persisted revision, batch
 * `apply` through a journal replayed at first use, and streaming reads and writes. The root itself may be a symlink (resolved
 * once); inside it a symlink is refused (and skipped when listing). Writes are serial per store and a read waits for the
 * writes already queued, so it never sees half a batch.
 */
export function createFolderStore(root: string, options: FolderStoreOptions): FolderStore {
  const hostRoot = root
  const mappedRoot = options.hostPrefix ? posix.join(options.hostPrefix, root.replaceAll('\\', '/')) : root
  const privates = (options.privatePrefixes ?? []).map((prefix) => prefix.replace(/\/*$/, '/'))
  const listeners = new Set<(paths: string[]) => void>()
  if (options.onChange) listeners.add(options.onChange)
  const own = new Map<string, number>()
  let base: string | null = null
  let revisionValue: number | null = null
  let tail: Promise<unknown> = Promise.resolve()
  let ready: Promise<void> | null = null

  const modeOf = (path: string) => privates.some((prefix) => path.startsWith(prefix)) ? 0o600 : 0o666

  function exclusive<T>(operation: () => Promise<T>): Promise<T> {
    const run = tail.catch(() => {}).then(operation)
    tail = run
    return run
  }
  const settled = () => tail.catch(() => {})

  function clean(path: string): string {
    const normal = cleanStorePath(path)
    if (normal === STORE_META || normal.startsWith(`${STORE_META}/`)) throw new Error(`Invalid workspace path: ${path}`)
    return normal
  }

  /** The real folder (symlinked roots resolved once); null while it does not exist. */
  async function folder(create = false): Promise<string | null> {
    if (base) return base
    try {
      if (create) await mkdir(mappedRoot, { recursive: true })
      base = await realpath(mappedRoot)
      return base
    } catch (error) {
      if (missingFile(error)) return null
      throw error
    }
  }

  /** The fs path of a clean relative path; no symlinks on the way. Null when a parent is missing and not `create`. */
  async function resolve(path: string, create: boolean): Promise<string | null> {
    const top = await folder(create)
    if (!top) return null
    const segments = path.split('/')
    let current = top
    for (let index = 0; index < segments.length - 1; index++) {
      current = join(current, segments[index])
      try {
        const stat = await lstat(current)
        if (stat.isSymbolicLink() || !stat.isDirectory()) throw new Error(`Invalid workspace path: ${path}`)
      } catch (error) {
        if (!missingFile(error)) throw error
        if (!create) return null
        await mkdir(current)
      }
    }
    return join(current, segments[segments.length - 1])
  }

  async function loadRevision(): Promise<number> {
    if (revisionValue !== null) return revisionValue
    const top = await folder()
    let value = 0
    if (top) {
      try { value = Number.parseInt((await readFile(join(top, REVISION), 'utf8')).trim(), 10) || 0 } catch (error) { if (!missingFile(error)) throw error }
    }
    return revisionValue = value
  }
  async function bump() {
    const next = (await loadRevision()) + 1
    const top = (await folder(true))!
    await mkdir(join(top, STORE_META), { recursive: true })
    await writeAtomicFile(join(top, REVISION), `${next}\n`, 64)
    revisionValue = next
  }

  function emit(paths: string[]) {
    if (!paths.length) return
    const now = Date.now()
    for (const [path, at] of own) if (now - at > OWN_WRITE_MS * 4) own.delete(path)
    for (const path of paths) own.set(path, now)
    for (const listener of [...listeners]) {
      try { listener(paths) } catch { /* a listener never breaks a write */ }
    }
  }

  async function replayJournal() {
    const top = await folder()
    if (!top) return
    const file = join(top, JOURNAL)
    let journal: Journal
    try { journal = JSON.parse(await readFile(file, 'utf8')) as Journal } catch (error) {
      if (missingFile(error)) return
      await rm(file, { force: true })
      return
    }
    for (const op of journal.ops ?? []) {
      const target = await resolve(clean(op.path), true)
      if (!target) continue
      if (op.temp) {
        const temp = join(top, clean(op.temp))
        try { await rename(temp, target) } catch (error) { if (!missingFile(error)) throw error }
      } else await rm(target, { force: true })
    }
    await bump()
    await rm(file, { force: true })
  }
  /** Finishes a leftover journal once, before the first use (shared by every caller, never queued behind the write lock). */
  const prepare = () => ready ??= replayJournal().catch((error) => { ready = null; throw error })
  async function readable() {
    await prepare()
    await settled()
  }

  async function removePaths(path: string, recursive: boolean): Promise<string[]> {
    const full = await resolve(path, false)
    if (!full) return []
    let stat
    try { stat = await lstat(full) } catch (error) { if (missingFile(error)) return []; throw error }
    if (stat.isDirectory() && !recursive) return []
    const removed = stat.isDirectory() ? (await listFrom(path)).map((file) => file.path) : [path]
    await rm(full, { recursive, force: true })
    return removed.length ? removed : [path]
  }

  async function listFrom(prefix: string): Promise<StoredFile[]> {
    const top = await folder()
    if (!top) return []
    const start = prefix ? await resolve(prefix, false) : top
    if (!start) return []
    const out: StoredFile[] = []
    async function walk(directory: string, relative: string) {
      let entries
      try { entries = await readdir(directory, { withFileTypes: true }) } catch (error) { if (missingFile(error)) return; throw error }
      for (const entry of entries) {
        if (!relative && entry.name === STORE_META) continue
        if (entry.isSymbolicLink()) continue
        const path = relative ? `${relative}/${entry.name}` : entry.name
        if (entry.isDirectory()) await walk(join(directory, entry.name), path)
        else if (entry.isFile() && !entry.name.endsWith('.tmp')) {
          const stat = await lstat(join(directory, entry.name))
          out.push({ path, size: stat.size, type: typeOfPath(path), mtime: stat.mtimeMs })
        }
      }
    }
    try {
      const stat = await lstat(start)
      if (stat.isSymbolicLink()) throw new Error(`Invalid workspace path: ${prefix}`)
      if (stat.isFile()) return [{ path: prefix, size: stat.size, type: typeOfPath(prefix), mtime: stat.mtimeMs }]
    } catch (error) { if (missingFile(error)) return []; throw error }
    await walk(start, prefix)
    return out.sort((a, b) => a.path.localeCompare(b.path))
  }

  async function statFile(path: string): Promise<StoredFile | null> {
    const full = await resolve(path, false)
    if (!full) return null
    try {
      const stat = await lstat(full)
      if (stat.isSymbolicLink()) throw new Error(`Invalid workspace path: ${path}`)
      return stat.isFile() ? { path, size: stat.size, type: typeOfPath(path), mtime: stat.mtimeMs } : null
    } catch (error) {
      if (missingFile(error)) return null
      throw error
    }
  }

  return {
    key: `folder:${hostRoot}`,
    id: options.id,
    root: hostRoot,
    incarnation: options.incarnation,
    onChange(listener) {
      listeners.add(listener)
      return () => { listeners.delete(listener) }
    },
    isOwnWrite(path) {
      const now = Date.now()
      for (const [written, at] of own) if (now - at < OWN_WRITE_MS && (written === path || written.startsWith(`${path}/`))) return true
      return false
    },
    external: (paths) => exclusive(async () => {
      await prepare()
      await bump()
      emit(paths)
    }),
    async read(path, maxBytes) {
      const target = clean(path)
      await readable()
      const file = await statFile(target)
      if (!file) return null
      if (file.size > maxBytes) throw new Error('File exceeds the storage limit.')
      try { return new Uint8Array(await readFile((await resolve(target, false))!)) } catch (error) {
        if (missingFile(error)) return null
        throw error
      }
    },
    write: (path, bytes, _type, maxBytes) => {
      const target = clean(path)
      return exclusive(async () => {
        await prepare()
        const full = (await resolve(target, true))!
        const { temp } = await stageAtomic(full, bytes, maxBytes, modeOf(target))
        await commitStaged(full, temp)
        await bump()
        emit([target])
      })
    },
    async list(prefix) {
      const target = prefix ? clean(prefix) : ''
      await readable()
      return listFrom(target)
    },
    remove: (path, recursive = false) => {
      const target = clean(path)
      return exclusive(async () => {
        await prepare()
        const removed = await removePaths(target, recursive)
        if (removed.length) { await bump(); emit(removed) }
        return removed.length
      })
    },
    async revision() {
      await readable()
      return loadRevision()
    },
    async stat(path) {
      const target = clean(path)
      await readable()
      return statFile(target)
    },
    async openRead(path, range) {
      const target = clean(path)
      await readable()
      const file = await statFile(target)
      return file ? streamFile((await resolve(target, false))!, file.size, range) : null
    },
    async writeFrom(path, source, _type, maxBytes) {
      const target = clean(path)
      await prepare()
      const full = await exclusive(async () => (await resolve(target, true))!)
      const { temp, size } = await stageAtomic(full, source, maxBytes, modeOf(target))
      return exclusive(async () => {
        try { await commitStaged(full, temp) } finally { await rm(temp, { force: true }) }
        await bump()
        emit([target])
        return size
      })
    },
    /**
     * All changes or none: temp files are written first, then the journal `.aistudio/journal.json`, then the files are
     * renamed or deleted and the journal removed. A crash in between is finished by the replay at the next open.
     */
    apply: (changes: readonly FileChange[]) => {
      const items = changes.map((change) => ({ change, path: clean(change.path) }))
      return exclusive(async () => {
        await prepare()
        const top = (await folder(true))!
        const staged: { path: string; full: string; temp?: string }[] = []
        try {
          for (const { change, path } of items) {
            const full = (await resolve(path, true))!
            if (change.bytes) staged.push({ path, full, temp: (await stageAtomic(full, change.bytes, change.maxBytes, modeOf(path))).temp })
            else staged.push({ path, full })
          }
          const journal: Journal = { version: 1, ops: staged.map((item) => ({ path: item.path, ...(item.temp ? { temp: item.temp.slice(top.length + 1).replaceAll('\\', '/') } : {}) })) }
          await mkdir(join(top, STORE_META), { recursive: true })
          await writeAtomicFile(join(top, JOURNAL), JSON.stringify(journal), 64 * 1024 * 1024)
        } catch (error) {
          for (const item of staged) if (item.temp) await rm(item.temp, { force: true })
          throw error
        }
        try {
          for (const item of staged) {
            if (item.temp) await commitStaged(item.full, item.temp)
            else await rm(item.full, { force: true })
          }
          await bump()
          await rm(join(top, JOURNAL), { force: true })
        } catch (error) {
          await replayJournal().catch(() => {})
          throw error
        }
        emit(staged.map((item) => item.path))
      })
    },
  }
}
