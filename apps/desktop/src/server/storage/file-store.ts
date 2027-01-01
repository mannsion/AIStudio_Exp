import { createReadStream } from 'node:fs'
import { lstat, mkdir, open, readdir, readFile, rename, rm } from 'node:fs/promises'
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path'
import { Readable } from 'node:stream'
import { missingFile, writeAtomicFile } from '../persistence/atomic-json'

/**
 * Where a workspace's files live. The app always works through a FileStore:
 * plain folders in normal use (src/server/storage/folder-store.ts), a plain
 * directory in tests. Paths are relative, slash-separated and never contain `..`.
 */
export type StoredFile = { path: string; size: number; type: string; mtime: number }
export type FileChange = { path: string; bytes: Uint8Array | null; type: string; maxBytes: number }

export type FileStore = {
  /** Identity for ordering operations: one queue per physical store. */
  readonly key: string
  /** Optional store creation identity for caches; does not change its shared operation queue. */
  readonly incarnation?: string
  read(path: string, maxBytes: number): Promise<Uint8Array | null>
  write(path: string, bytes: Uint8Array, type: string, maxBytes: number): Promise<void>
  /** Every file under `prefix` (recursive); '' lists everything. */
  list(prefix: string): Promise<StoredFile[]>
  /** Delete a file, or everything under the path when `recursive`. Returns how many files went. */
  remove(path: string, recursive?: boolean): Promise<number>
  /** Monotonic committed revision, when the backend supports it. Requires unlocked storage. */
  revision?(): Promise<number>
  /** Atomically commit all file changes, exposing no intermediate state. */
  apply?(changes: readonly FileChange[]): Promise<void>
  /** One file's size and time, or null when missing (large media: no read into memory). */
  stat?(path: string): Promise<StoredFile | null>
  /** Stream a file, or the inclusive byte range of it (`end` defaults to the last byte); null when missing. */
  openRead?(path: string, range?: { start: number; end?: number }): Promise<ReadableStream<Uint8Array> | null>
  /** Write a file from a stream (atomic: temp + rename); returns the bytes written. Throws past `maxBytes`. */
  writeFrom?(path: string, source: ReadableStream<Uint8Array>, type: string, maxBytes: number): Promise<number>
}

export class StorageLockedError extends Error {
  constructor(message = 'The workspace is locked.') {
    super(message)
    this.name = 'StorageLockedError'
  }
}

export function cleanStorePath(path: string): string {
  const parts = path.replaceAll('\\', '/').split('/').filter((part) => part !== '')
  if (!parts.length || parts.some((part) => part === '.' || part === '..') || /[\u0000-\u001f]/.test(path)) {
    throw new Error(`Invalid workspace path: ${path}`)
  }
  return parts.join('/')
}

/**
 * Stage content (bytes or a stream) in a hidden `.tmp` file beside `path`, synced and closed; `commitStaged` renames it into
 * place. A stream longer than `maxBytes` throws and leaves nothing behind. `mode` applies to the new file (0600 for private).
 */
export async function stageAtomic(path: string, content: Uint8Array | ReadableStream<Uint8Array>, maxBytes: number, mode = 0o666): Promise<{ temp: string; size: number }> {
  if (content instanceof Uint8Array && content.byteLength > maxBytes) throw new Error('Document exceeds the storage limit.')
  const temp = join(dirname(path), `.${basename(path)}.${crypto.randomUUID()}.tmp`)
  let size = 0
  try {
    const handle = await open(temp, 'wx', mode)
    try {
      if (content instanceof Uint8Array) { await handle.writeFile(content); size = content.byteLength }
      else {
        const reader = content.getReader()
        try {
          for (;;) {
            const { done, value } = await reader.read()
            if (done) break
            size += value.byteLength
            if (size > maxBytes) throw new Error('File exceeds the storage limit.')
            await handle.write(value)
          }
        } finally { reader.releaseLock() }
      }
      await handle.sync()
    } finally { await handle.close() }
    return { temp, size }
  } catch (error) {
    await rm(temp, { force: true })
    throw error
  }
}

/** Replace `path` with a staged file; refuses to replace a symlink or a directory. */
export async function commitStaged(path: string, temp: string) {
  try {
    try {
      const stat = await lstat(path)
      if (stat.isSymbolicLink() || !stat.isFile()) throw new Error('Cannot replace a symlink or non-file.')
    } catch (error) { if (!missingFile(error)) throw error }
    await rename(temp, path)
  } finally { await rm(temp, { force: true }) }
}

/** Stream a file or its inclusive byte range (a shared helper of the disk and folder stores). */
export function streamFile(path: string, size: number, range?: { start: number; end?: number }): ReadableStream<Uint8Array> {
  const start = range?.start ?? 0
  const end = Math.min(range?.end ?? size - 1, size - 1)
  if (start < 0 || (range?.end !== undefined && range.end < start)) throw new RangeError('Invalid byte range.')
  if (size === 0 || start >= size) return new ReadableStream<Uint8Array>({ start(controller) { controller.close() } })
  return Readable.toWeb(createReadStream(path, { start, end })) as unknown as ReadableStream<Uint8Array>
}

const queues = new Map<string, Promise<unknown>>()

/**
 * Typed helpers over a FileStore: one queue per store keeps read/modify/write
 * sequences ordered, and every write reports a change.
 */
export function createFiles(store: FileStore, onChange: () => void = () => {}) {
  function serial<T>(operation: () => Promise<T>): Promise<T> {
    const previous = queues.get(store.key) ?? Promise.resolve()
    const pending = previous.catch(() => {}).then(operation)
    queues.set(store.key, pending)
    void pending.finally(() => { if (queues.get(store.key) === pending) queues.delete(store.key) }).catch(() => {})
    return pending
  }
  return {
    store,
    serial,
    readBytes: (path: string, maxBytes: number) => store.read(cleanStorePath(path), maxBytes),
    async readJson(path: string, maxBytes: number): Promise<unknown | null> {
      const bytes = await store.read(cleanStorePath(path), maxBytes)
      return bytes ? JSON.parse(new TextDecoder().decode(bytes)) : null
    },
    async writeJson(path: string, value: unknown, maxBytes: number) {
      await store.write(cleanStorePath(path), new TextEncoder().encode(`${JSON.stringify(value, null, 2)}\n`), 'application/json', maxBytes)
      onChange()
    },
    async writeBytes(path: string, bytes: Uint8Array, type: string, maxBytes: number) {
      await store.write(cleanStorePath(path), bytes, type, maxBytes)
      onChange()
    },
    list: (prefix: string) => store.list(prefix ? cleanStorePath(prefix) : ''),
    async remove(path: string, recursive = false) {
      const removed = await store.remove(cleanStorePath(path), recursive)
      if (removed) onChange()
      return removed
    },
  }
}

export type Files = ReturnType<typeof createFiles>

/** A plain directory (tests and tools only): no symlinks anywhere on the way, atomic writes. */
export function createDiskFileStore(rootPath: string): FileStore {
  const root = resolve(rootPath)

  async function safe(path: string, create = false): Promise<string | null> {
    const full = join(root, path)
    const rel = relative(root, full)
    if (rel.startsWith('..') || isAbsolute(rel)) throw new Error('Invalid workspace path.')
    let current = root
    const segments = rel.split(/[\\/]/).filter(Boolean)
    for (let index = 0; index <= segments.length - 1; index++) {
      const directory = index === 0 ? root : current
      if (create) await mkdir(directory, { recursive: true })
      try {
        const stat = await lstat(directory)
        if (stat.isSymbolicLink() || !stat.isDirectory()) throw new Error('Design asset directories must be real workspace directories.')
      } catch (error) {
        if (missingFile(error) && !create) return null
        throw error
      }
      current = join(current, segments[index])
    }
    return full
  }

  return {
    key: `disk:${root}`,
    async read(path, maxBytes) {
      const full = await safe(path)
      if (!full) return null
      try {
        const stat = await lstat(full)
        if (stat.isSymbolicLink() || !stat.isFile()) throw new Error('Invalid design asset file.')
        if (stat.size > maxBytes) throw new Error('Design asset file exceeds the storage limit.')
        return new Uint8Array(await readFile(full))
      } catch (error) {
        if (missingFile(error)) return null
        throw error
      }
    },
    async write(path, bytes, _type, maxBytes) {
      const full = await safe(path, true)
      await writeAtomicFile(full!, bytes, maxBytes)
    },
    async stat(path) {
      const full = await safe(path)
      if (!full) return null
      try {
        const stat = await lstat(full)
        if (stat.isSymbolicLink()) throw new Error('Invalid design asset file.')
        return stat.isFile() ? { path, size: stat.size, type: 'application/octet-stream', mtime: stat.mtimeMs } : null
      } catch (error) {
        if (missingFile(error)) return null
        throw error
      }
    },
    async openRead(path, range) {
      const file = await this.stat!(path)
      return file ? streamFile(join(root, path), file.size, range) : null
    },
    async writeFrom(path, source, _type, maxBytes) {
      const full = (await safe(path, true))!
      const { temp, size } = await stageAtomic(full, source, maxBytes)
      await commitStaged(full, temp)
      return size
    },
    async list(prefix) {
      const base = prefix ? await safe(prefix) : root
      if (!base) return []
      const out: StoredFile[] = []
      async function walk(directory: string) {
        let entries
        try { entries = await readdir(directory, { withFileTypes: true }) } catch (error) { if (missingFile(error)) return; throw error }
        for (const entry of entries) {
          const full = join(directory, entry.name)
          if (entry.isSymbolicLink()) throw new Error('Symlinked workspace files are not supported.')
          if (entry.isDirectory()) await walk(full)
          else if (entry.isFile() && !entry.name.endsWith('.tmp')) {
            const stat = await lstat(full)
            out.push({ path: relative(root, full).split(/[\\/]/).join('/'), size: stat.size, type: 'application/octet-stream', mtime: stat.mtimeMs })
          }
        }
      }
      try {
        const stat = await lstat(base)
        if (stat.isSymbolicLink()) throw new Error('Symlinked workspace files are not supported.')
        if (stat.isFile()) return [{ path: prefix, size: stat.size, type: 'application/octet-stream', mtime: stat.mtimeMs }]
      } catch (error) { if (missingFile(error)) return []; throw error }
      await walk(base)
      return out.sort((a, b) => a.path.localeCompare(b.path))
    },
    async remove(path, recursive = false) {
      const full = await safe(path)
      if (!full) return 0
      const files = recursive ? await this.list(path) : []
      try {
        const stat = await lstat(full)
        if (stat.isDirectory() && !recursive) return 0
        await rm(full, { recursive, force: true })
        return stat.isDirectory() ? files.length : 1
      } catch (error) {
        if (missingFile(error)) return 0
        throw error
      }
    },
  }
}
