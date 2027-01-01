/**
 * Disk storage: plain folders, no vault, no encryption. Types shared by the server
 * (src/server/storage/) and the client (Settings › Storage, the workspace list). Every path is an absolute
 * host path; the server maps it into a container when it runs in one (`AISTUDIO_HOST_PREFIX`).
 */

/** The global store's id in change events and the event bus scope `global` (never a workspace id). */
export const GLOBAL_STORE_ID = 'global'

/** A media area a plugin's storage root belongs to; everything else lives in the workspace folder. */
export type StorageArea = 'images' | 'videos'

/** A plugin manifest's storage root: workspace paths under `prefix` live in `area`. */
export type StorageRoot = { prefix: string; area: StorageArea }

/** Settings › Storage. Null means the default: workspaces → `<root>/workspaces`, images/videos → inside each workspace. */
export type StorageSettings = {
  workspaces: string | null
  images: string | null
  videos: string | null
}

/** Where the root came from: the env (`AISTUDIO_STORAGE_ROOT`), the pointer file in the config folder, or the OS default. */
export type StorageRootSource = 'env' | 'pointer' | 'default'

/** The effective folders, resolved. */
export type StoragePaths = {
  root: string
  rootSource: StorageRootSource
  /** The OS default root (what "Reset" returns to). */
  defaultRoot: string
  /** The pointer file (Settings › Storage writes it). */
  pointerFile: string
  /** A root saved for the next start, when it differs from the running one. */
  pendingRoot: string | null
  global: string
  workspaces: string
  images: string | null
  videos: string | null
}

/** One workspace's folders. `images`/`videos` null: inside `folder`. */
export type WorkspacePaths = { folder: string; images: string | null; videos: string | null }

export type WorkspaceState = 'ready' | 'unavailable'

export type WorkspaceEntry = {
  id: string
  name: string
  paths: WorkspacePaths
  state: WorkspaceState
  /** Why it is unavailable, naming the folder that could not be read or written; null when ready. */
  problem: string | null
  createdAt: number
  lastOpenedAt: number | null
}

export type CreateWorkspaceInput = {
  name: string
  /** Overrides; each missing one takes the default (Settings › Storage). */
  paths?: Partial<WorkspacePaths>
  disabledPlugins?: string[]
}

/** What the create dialog previews before it creates anything. */
export type WorkspacePathsPreview = { paths: WorkspacePaths; problems: string[] }
