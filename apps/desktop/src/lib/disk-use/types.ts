/** Settings › Disk use: what the measurement found and what can be removed. Shared by the server (src/server/disk-use/) and the page. */

/** The state of one entry a plugin lists for the page (a character), in words the plugin and the page share. */
export type DiskUseStatus = 'finished' | 'in-progress' | 'unfinished'

/** What a plugin's disk-use provider says about one thing it keeps in a workspace. `folder` is relative to the workspace. */
export type DiskUseEntry = { id: string; name: string; status: DiskUseStatus; folder: string }

/** A folder or file row with its measured size (allocated bytes). */
export type DiskRow = {
  key: string
  label: string
  /** a line of plain words under the label: what it is, or why it is listed */
  detail: string | null
  path: string
  bytes: number
  files: number
}

export type DiskCharacter = DiskUseEntry & {
  path: string
  bytes: number
  /** plain words when it cannot be removed here; null when it can */
  blocked: string | null
  /** an extra warning before removing it; null for none */
  warning: string | null
}

export type DiskWorkspace = {
  id: string
  name: string
  state: 'ready' | 'unavailable'
  /** why it is unavailable, naming the folder */
  problem: string | null
  /** its folders as registered */
  folder: string
  images: string | null
  videos: string | null
  /** the whole workspace: its folder and the images/videos folders that live outside it */
  bytes: number
  rows: DiskRow[]
  characters: DiskCharacter[]
}

/** An older storage root left on disk (renamed `<root>.old-…`, or one the workspace registry still names). */
export type FormerRoot = { path: string; bytes: number; files: number; reason: string }

export type DiskReport = {
  measuredAt: number
  durationMs: number
  root: string
  rootBytes: number
  /** the disk the root is on */
  disk: { total: number; free: number } | null
  /** the root's own folders: global, backups, workspaces, anything else */
  rootRows: DiskRow[]
  /** inside global/: settings, state, registry; private/ is one size only */
  globalRows: DiskRow[]
  backupRows: DiskRow[]
  /** the workspaces folder itself, when it is not inside the root */
  workspacesFolder: DiskRow | null
  workspaces: DiskWorkspace[]
  /** folders in the workspaces folder that no registered workspace uses */
  unregistered: DiskRow[]
  formerRoots: FormerRoot[]
  /** entries the measurement could not read */
  unreadable: number
  /** things that could not be listed or checked (a plugin's list failed, a folder could not be read), in plain words */
  problems: string[]
}

export type MeasureStatus =
  | { state: 'idle' }
  | { state: 'running'; startedAt: number; counted: number; step: string }
  | { state: 'done'; report: DiskReport }
  | { state: 'failed'; error: string }

/** One thing the page can remove; the server re-checks every target against a fresh measurement before touching it. */
export type RemovalTarget =
  | { kind: 'docker-image'; ref: string }
  | { kind: 'build-cache' }
  | { kind: 'character'; workspaceId: string; id: string }
  | { kind: 'former-root'; path: string }

export type RemovalItem = {
  /** unique within a selection */
  key: string
  target: RemovalTarget
  label: string
  detail: string | null
  /** bytes the removal is expected to free (measured sizes, not a guess) */
  freed: number
  /** a warning shown beside it in the confirmation */
  warning: string | null
}

export type RemovalResult = { ok: true; freed: number; note: string | null } | { ok: false; error: string }

/** Weightroom's own measurement of the model library, reduced to what this page shows (its Storage page has the rest). */
export type ModelLibrarySummary =
  | { ok: true; home: string; measuredAt: string; total: number; models: number; metadata: number; leftovers: number; records: number; disk: { total: number; free: number } | null }
  | { ok: false; error: string }
