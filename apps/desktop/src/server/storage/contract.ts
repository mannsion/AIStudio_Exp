import type { FileStore } from './file-store'
import type {
  CreateWorkspaceInput, StoragePaths, StorageRoot, StorageSettings, WorkspaceEntry, WorkspacePaths, WorkspacePathsPreview,
} from '../../lib/storage/types'

/**
 * The storage service, implemented in `./service.ts` as `storage` (a process singleton). Callers never
 * touch folders directly: the global store and each workspace's store are FileStores.
 */
export class WorkspaceUnavailableError extends Error {
  constructor(readonly workspaceId: string, readonly problem: string) {
    super(`This workspace's storage is unavailable: ${problem}`)
    this.name = 'WorkspaceUnavailableError'
  }
}

export class StorageUnavailableError extends Error {
  constructor(readonly path: string, message = `Storage is unavailable: ${path}`) {
    super(message)
    this.name = 'StorageUnavailableError'
  }
}

/** One change a store reports: `store` is 'global' or a workspace id; `paths` are store-relative. */
export type StorageChange = { store: 'global' | string; paths: string[] }

export type StorageService = {
  /** The effective folders; throws StorageUnavailableError when the root cannot be read and written. */
  paths(): Promise<StoragePaths>
  /** Whether the root is usable now (the storage gate), with the problem when it is not. */
  check(): Promise<{ ok: true; paths: StoragePaths } | { ok: false; path: string; problem: string }>
  settings(): Promise<StorageSettings>
  updateSettings(patch: Partial<StorageSettings>): Promise<StorageSettings>
  /** Saves the root for the next start (the pointer file); null returns to the OS default. Moves nothing. */
  setRoot(root: string | null): Promise<StoragePaths>
  /** `<root>/global` as a FileStore (settings, settings-meta, state, private, registry). */
  globalStore(): FileStore
  workspaces: {
    /** Every registered workspace, availability probed now. */
    list(): Promise<WorkspaceEntry[]>
    get(id: string): Promise<WorkspaceEntry | null>
    /** Probe one again (after a drive was mounted). */
    refresh(id: string): Promise<WorkspaceEntry>
    /** The folders a new workspace would get, and why they cannot be used, without creating anything. */
    preview(input: CreateWorkspaceInput): Promise<WorkspacePathsPreview>
    create(input: CreateWorkspaceInput): Promise<WorkspaceEntry>
    /** Register an existing workspace folder (it holds aistudio.workspace.json). */
    add(folder: string): Promise<WorkspaceEntry>
    /** Point a workspace at other folders; moves nothing. */
    relocate(id: string, paths: Partial<WorkspacePaths>): Promise<WorkspaceEntry>
    rename(id: string, name: string): Promise<WorkspaceEntry>
    markOpened(id: string): Promise<void>
    /** Remove from the list; files stay where they are. */
    forget(id: string): Promise<void>
    /** Delete its folder and its own area folders for good (only while ready), then forget it. */
    delete(id: string): Promise<void>
    /** Its composite FileStore (areas mapped by the plugins' storage roots). Throws WorkspaceUnavailableError. */
    store(id: string): FileStore
  }
  /** The plugins' storage roots, from the manifests. */
  roots(): readonly StorageRoot[]
  onChange(listener: (change: StorageChange) => void): () => void
}
