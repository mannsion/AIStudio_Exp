import { mkdir, rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { pluginManifests } from '~/plugins/registry/manifests'
import type { StoragePaths, StorageRoot, WorkspaceEntry } from '../../lib/storage/types'
import { GLOBAL_STORE_ID } from '../../lib/storage/types'
import { processSingleton } from '../process-singleton'
import { createWorkspaceStore } from './composite-store'
import type { StorageChange, StorageService } from './contract'
import { StorageUnavailableError, WorkspaceUnavailableError } from './contract'
import type { FileStore } from './file-store'
import { createFolderStore, STORE_META } from './folder-store'
import type { FolderStore } from './folder-store'
import { createLocations } from './locations'
import type { Locations } from './locations'
import { createWorkspaceRegistry } from './registry'
import type { WorkspaceRegistry } from './registry'
import { watchFolderStore } from './watch'

/** State only (process singleton): the code is replaced on a hot reload, these objects are not. */
type State = {
  locations: Locations | null
  global: FolderStore | null
  registry: WorkspaceRegistry | null
  stopWatch: (() => void) | null
  watching: boolean
  entries: Map<string, WorkspaceEntry>
  stores: Map<string, { signature: string; store: FileStore }>
  listeners: Set<(change: StorageChange) => void>
}

const state = processSingleton<State>('storage.service', () => ({
  locations: null, global: null, registry: null, stopWatch: null, watching: false,
  entries: new Map(), stores: new Map(), listeners: new Set(),
}))

/** Whether a process's main module is a test file: `bun test` runs each test file as the main module. */
export function isTestMain(mainModule: string | undefined): boolean {
  return Boolean(mainModule && /[._]test\.[cm]?[jt]sx?$/.test(mainModule.split(/[?#]/)[0]!))
}

/** This process's main module, when the runtime exposes it. */
function mainModule(): string | undefined {
  try { return (globalThis as { Bun?: { main?: string } }).Bun?.main ?? process.argv[1] } catch { return undefined }
}

/**
 * A test process never opens the app's own storage. The settings engine reconciles the global store against the seeds of the
 * checkout a process runs from, so a test that reaches this service from a copy of the app with other seed versions rewrites the
 * user's settings (2026-11-12: a test run from a copy with newer seeds upgraded the real store to that copy's unfinished catalog,
 * and the running app could no longer read its settings). Under `bun test` this service therefore works only on a root named
 * by AISTUDIO_STORAGE_ROOT, which a test sets to a temporary folder; code under test is given its own stores (`createFolderStore`,
 * `createDiskFileStore`) and never comes here.
 */
function locations(): Locations {
  if (state.locations) return state.locations
  if (isTestMain(mainModule()) && !process.env.AISTUDIO_STORAGE_ROOT?.trim()) {
    throw new Error('A test reached the app\'s own storage. Give the code under test its own store, or set AISTUDIO_STORAGE_ROOT to a temporary folder for this test.')
  }
  return state.locations = createLocations()
}

function emit(change: StorageChange) {
  for (const listener of [...state.listeners]) {
    try { listener(change) } catch { /* a listener never breaks a write */ }
  }
}

function roots(): readonly StorageRoot[] {
  return pluginManifests.flatMap((manifest) => manifest.storage?.roots ?? [])
}

function global(): FolderStore {
  return state.global ??= createFolderStore(locations().paths().global, {
    id: GLOBAL_STORE_ID, privatePrefixes: ['private/'], hostPrefix: locations().hostPrefix,
    onChange: (paths) => emit({ store: GLOBAL_STORE_ID, paths }),
  })
}

function registry(): WorkspaceRegistry {
  return state.registry ??= createWorkspaceRegistry({
    global: () => global(), paths: () => locations().paths(), settings: () => locations().settings(), roots,
    real: (path) => locations().real(path),
  })
}

/** Remember what the registry last said, so `workspaces.store(id)` can answer without probing. */
function remember(entry: WorkspaceEntry): WorkspaceEntry {
  state.entries.set(entry.id, entry)
  return entry
}
function rememberAll(entries: WorkspaceEntry[]): WorkspaceEntry[] {
  state.entries = new Map(entries.map((entry) => [entry.id, entry]))
  for (const id of state.stores.keys()) if (!state.entries.has(id)) state.stores.delete(id)
  return entries
}
function drop(id: string) {
  state.entries.delete(id)
  state.stores.delete(id)
}

async function check(): Promise<Awaited<ReturnType<StorageService['check']>>> {
  const l = locations()
  const paths = l.paths()
  let attempt = paths.root
  try {
    await mkdir(l.real(paths.root), { recursive: true })
    attempt = paths.global
    await mkdir(join(l.real(paths.global), STORE_META), { recursive: true })
    const probe = join(l.real(paths.global), STORE_META, `check-${crypto.randomUUID()}.tmp`)
    await writeFile(probe, 'ok')
    await rm(probe, { force: true })
  } catch (error) {
    return { ok: false, path: attempt, problem: error instanceof Error ? error.message : 'The folder cannot be written.' }
  }
  if (!state.watching) {
    state.watching = true
    watchFolderStore(global(), { hostPrefix: l.hostPrefix }).then((stop) => { state.stopWatch = stop }, () => { state.watching = false })
  }
  return { ok: true, paths }
}

function workspaceStore(id: string): FileStore {
  const entry = state.entries.get(id)
  if (!entry) throw new WorkspaceUnavailableError(id, 'The workspace list has not been read yet.')
  if (entry.state !== 'ready') throw new WorkspaceUnavailableError(id, entry.problem ?? 'its folders cannot be read')
  const mapped = roots()
  const signature = JSON.stringify([entry.paths, mapped])
  const cached = state.stores.get(id)
  if (cached?.signature === signature) return cached.store
  const hostPrefix = locations().hostPrefix
  const member = (folder: string) => createFolderStore(folder, { id, hostPrefix, onChange: (paths) => emit({ store: id, paths }) })
  const store = createWorkspaceStore({
    id, incarnation: crypto.randomUUID(), folder: member(entry.paths.folder),
    images: entry.paths.images ? member(entry.paths.images) : null,
    videos: entry.paths.videos ? member(entry.paths.videos) : null,
    roots: mapped,
  })
  state.stores.set(id, { signature, store })
  return store
}

/** The storage service; callers import this one object. */
export const storage: StorageService = {
  async paths(): Promise<StoragePaths> {
    const result = await check()
    if (!result.ok) throw new StorageUnavailableError(result.path, `Storage is unavailable: ${result.path} (${result.problem})`)
    return result.paths
  },
  check,
  settings: async () => locations().settings(),
  updateSettings: async (patch) => locations().updateSettings(patch),
  async setRoot(root) {
    locations().setRoot(root)
    return locations().paths()
  },
  globalStore: () => global(),
  workspaces: {
    list: async () => rememberAll(await registry().list()),
    async get(id) {
      const entry = await registry().get(id)
      if (entry) remember(entry)
      else drop(id)
      return entry
    },
    refresh: async (id) => remember(await registry().refresh(id)),
    preview: (input) => registry().preview(input),
    create: async (input) => remember(await registry().create(input)),
    add: async (folder) => remember(await registry().add(folder)),
    relocate: async (id, paths) => remember(await registry().relocate(id, paths)),
    rename: async (id, name) => remember(await registry().rename(id, name)),
    markOpened: (id) => registry().markOpened(id),
    async forget(id) {
      await registry().forget(id)
      drop(id)
    },
    async delete(id) {
      await registry().delete(id)
      drop(id)
    },
    /** Needs the workspace's entry to be known: call list/get/refresh (or create/add) for it first. */
    store: workspaceStore,
  },
  roots,
  onChange(listener) {
    state.listeners.add(listener)
    return () => { state.listeners.delete(listener) }
  },
}
