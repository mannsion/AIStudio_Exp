import { createFiles, type FileChange, type FileStore } from '../storage/file-store'
import { storage } from '../storage/service'
import { desktopBootstrap } from '../../lib/policies/bootstrap'

function statePath(id: string) {
  if (!id || /[\\\u0000-\u001f]/.test(id) || id.split('/').some((part) => !part || part === '.' || part === '..')) throw new Error('Invalid global state identifier.')
  return `state/${id}.json`
}

/** The same envelope is used by standalone state writes and atomic settings/state transactions. */
export function globalStateChange<T>(id: string, value: T, maxBytes = desktopBootstrap.state.documentBytes): FileChange {
  if (value === undefined) throw new Error('Global state requires an explicit value.')
  const bytes = new TextEncoder().encode(`${JSON.stringify({ $schema: 'aistudio.state/v1', version: 1, value }, null, 2)}\n`)
  if (bytes.byteLength > maxBytes) throw new Error('Global state exceeds its storage limit.')
  return { path: statePath(id), bytes, type: 'application/json', maxBytes }
}

/** Runtime state is global data, separate from editable/exportable settings. */
export async function readGlobalStateValue<T>(store: Pick<FileStore, 'read'>, id: string, fallback: T, maxBytes = desktopBootstrap.state.documentBytes): Promise<T> {
    const bytes = await store.read(statePath(id), maxBytes)
    const value = bytes === null ? null : JSON.parse(new TextDecoder().decode(bytes)) as { $schema?: string; version?: number; value?: T } | null
    if (value === null) return structuredClone(fallback)
    if (value.$schema !== 'aistudio.state/v1' || value.version !== 1 || !Object.hasOwn(value, 'value')) throw new Error('Unsupported global state document.')
    return value.value as T
}

export function createGlobalStateStore(source: FileStore | (() => FileStore)) {
  const files = () => createFiles(typeof source === 'function' ? source() : source)
  return {
    async read<T>(id: string, fallback: T, maxBytes = desktopBootstrap.state.documentBytes): Promise<T> {
      return readGlobalStateValue(files().store, id, fallback, maxBytes)
    },
    async write<T>(id: string, value: T, maxBytes = desktopBootstrap.state.documentBytes): Promise<void> {
      const store = files()
      const change = globalStateChange(id, value, maxBytes)
      await store.serial(() => store.store.write(change.path, change.bytes!, change.type, change.maxBytes))
    },
    async update<T>(id: string, fallback: T, mutate: (value: T) => T | Promise<T>, maxBytes = desktopBootstrap.state.documentBytes): Promise<T> {
      const store = files()
      return store.serial(async () => {
        const value = await mutate(await readGlobalStateValue(store.store, id, fallback, maxBytes))
        const change = globalStateChange(id, value, maxBytes)
        await store.store.write(change.path, change.bytes!, change.type, change.maxBytes)
        return value
      })
    },
  }
}

export const globalState = createGlobalStateStore(() => storage.globalStore())
