import { watch } from 'node:fs'
import { mkdir } from 'node:fs/promises'
import { join, posix, relative, sep } from 'node:path'
import { STORE_META } from './folder-store'
import type { FolderStore } from './folder-store'

export type WatchOptions = {
  /** Container mount of the host filesystem (the watched fs path is `<prefix>/<root>`). */
  hostPrefix?: string | null
  debounceMs?: number
  /** Replaceable in tests. */
  watchFs?: (path: string, options: { recursive: boolean }) => AsyncIterable<{ paths: string[] }> & { close(): void }
}

function defaultWatchFs(folder: string, options: { recursive: boolean }): AsyncIterable<{ paths: string[] }> & { close(): void } {
  const queue: { paths: string[] }[] = []
  let wake: (() => void) | null = null
  let done = false
  const watcher = watch(folder, { recursive: options.recursive }, (_event, filename) => {
    if (!filename) return
    queue.push({ paths: [join(folder, String(filename))] })
    wake?.()
    wake = null
  })
  const close = () => {
    done = true
    try { watcher.close() } catch { /* already closed */ }
    wake?.()
    wake = null
  }
  return {
    close,
    [Symbol.asyncIterator]() {
      return {
        async next() {
          while (!queue.length && !done) await new Promise<void>((resolve) => { wake = resolve })
          if (queue.length) return { value: queue.shift()!, done: false }
          return { value: undefined as never, done: true }
        },
      }
    },
  }
}

/**
 * Turns edits made outside the app into change events: a recursive watcher on the store's folder, debounced,
 * ignoring `.aistudio/`, `*.tmp` and what the store itself wrote in the last second. Each batch bumps the store's revision
 * and emits its paths. Returns the stop function. Workspace folders are not watched.
 */
export async function watchFolderStore(store: FolderStore, options: WatchOptions = {}): Promise<() => void> {
  const watchFs = options.watchFs ?? defaultWatchFs
  const debounceMs = options.debounceMs ?? 200
  const folder = options.hostPrefix ? posix.join(options.hostPrefix, store.root.replaceAll('\\', '/')) : store.root
  await mkdir(folder, { recursive: true })
  const watcher = watchFs(folder, { recursive: true })
  const pending = new Set<string>()
  let timer: ReturnType<typeof setTimeout> | undefined
  let stopped = false

  async function flush() {
    timer = undefined
    const paths = [...pending].filter((path) => !store.isOwnWrite(path))
    pending.clear()
    if (!paths.length || stopped) return
    try { await store.external(paths) } catch { /* an unreadable store reports itself on its next use */ }
  }

  void (async () => {
    try {
      for await (const event of watcher) {
        for (const full of event.paths) {
          const path = relative(folder, full).split(sep).join('/')
          if (!path || path.startsWith('..') || path === STORE_META || path.startsWith(`${STORE_META}/`) || path.endsWith('.tmp')) continue
          pending.add(path)
        }
        if (pending.size && timer === undefined) timer = setTimeout(() => { void flush() }, debounceMs)
      }
    } catch { /* the watcher was closed or the folder went away */ }
  })()

  return () => {
    stopped = true
    if (timer !== undefined) clearTimeout(timer)
    try { watcher.close() } catch { /* already closed */ }
  }
}
