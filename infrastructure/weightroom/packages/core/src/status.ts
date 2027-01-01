/**
 * Where a source model (or one version of it) stands for this library: available, queued,
 * downloading, paused, failed or installed. Derived only from what the server reports — download
 * jobs (matched by the `SourceKeys` of their `params.ref`) and the installed records — so every
 * view (browse cards, the detail's download action, the Downloads page) agrees.
 */
import { keysOfRef, type SourceKeys } from './references.ts'
import type { Job, RemoteFile } from './types.ts'

/** Which source models and versions the library holds (`GET /api/installed`): key → record ids. */
export type InstalledSources = { models: Record<string, string[]>; versions: Record<string, string[]> }

export type ModelStatus =
  | { state: 'available' }
  | { state: 'queued' | 'downloading' | 'paused' | 'failed'; job: Job }
  | { state: 'installed'; modelIds: string[] }

/** What to look up: a model (any version) when `version` is absent, else that version. */
export type StatusTarget = SourceKeys & {
  /** the version a reference without one resolves to (the newest); a job for `hf:org/repo` counts for it */
  latest?: boolean
}

/** Download jobs grouped by the keys of their ref, built once per jobs list. */
export type DownloadJobIndex = {
  byModel: Map<string, Job[]>
  byVersion: Map<string, Job[]>
  /** jobs whose ref names no version, by model key */
  unversioned: Map<string, Job[]>
}

function add(map: Map<string, Job[]>, key: string, job: Job) {
  const list = map.get(key)
  if (list) list.push(job)
  else map.set(key, [job])
}

export function indexDownloadJobs(jobs: readonly Job[]): DownloadJobIndex {
  const index: DownloadJobIndex = { byModel: new Map(), byVersion: new Map(), unversioned: new Map() }
  for (const job of jobs) {
    if (job.type !== 'download' || typeof job.params.ref !== 'string') continue
    const keys = keysOfRef(job.params.ref)
    if (!keys) continue
    add(index.byModel, keys.model, job)
    if (keys.version) add(index.byVersion, keys.version, job)
    else add(index.unversioned, keys.model, job)
  }
  return index
}

/** Group installed records (their `ModelSummary.sourceRef`) by source model and version key. */
export function installedSourcesOf(items: readonly { id: string; sourceRef: string }[]): InstalledSources {
  const installed: InstalledSources = { models: {}, versions: {} }
  for (const item of items) {
    const keys = keysOfRef(item.sourceRef)
    if (!keys) continue
    ;(installed.models[keys.model] ??= []).push(item.id)
    if (keys.version) (installed.versions[keys.version] ??= []).push(item.id)
  }
  return installed
}

/**
 * Installed records for a file selection, from a resolve preview's per-file sha256 matches
 * (`ResolvePreview.installed`): every selected file the source publishes a hash for must be in
 * the library. `undefined` when none of them has a hash (then only the version key can tell).
 */
export function installedForFiles(files: readonly RemoteFile[], selected: Iterable<string>, installed: Readonly<Record<string, string>>): string[] | undefined {
  const chosen = new Set(selected)
  const hashed = files.filter((file) => chosen.has(file.path) && file.sha256)
  if (hashed.length === 0) return undefined
  const ids = hashed.map((file) => installed[file.path])
  return ids.every(Boolean) ? [...new Set(ids)] : []
}

/** The records that count as installed for a target, from the installed-sources index. */
export function installedFor(target: SourceKeys, installed: InstalledSources | undefined): string[] {
  if (!installed) return []
  return (target.version ? installed.versions[target.version] : installed.models[target.model]) ?? []
}

const ACTIVE: Partial<Record<Job['state'], { rank: number; state: 'downloading' | 'queued' | 'paused' }>> = {
  running: { rank: 0, state: 'downloading' },
  queued: { rank: 1, state: 'queued' },
  paused: { rank: 2, state: 'paused' },
}

const newestFirst = (a: Job, b: Job) => (b.finishedAt ?? b.createdAt).localeCompare(a.finishedAt ?? a.createdAt)

/**
 * Work in progress wins (running, then queued, then paused — so a second job never hides the one
 * that is moving); otherwise installed records; otherwise the newest finished job decides: failed
 * shows its error, done or cancelled (and then removed from the library) is available again.
 */
export function statusOf(target: StatusTarget, jobs: DownloadJobIndex, installedIds: readonly string[] = []): ModelStatus {
  const matching = target.version
    ? [...(jobs.byVersion.get(target.version) ?? []), ...(target.latest ? jobs.unversioned.get(target.model) ?? [] : [])]
    : jobs.byModel.get(target.model) ?? []

  let active: { rank: number; state: 'downloading' | 'queued' | 'paused'; job: Job } | null = null
  for (const job of matching) {
    const spec = ACTIVE[job.state]
    if (!spec) continue
    if (!active || spec.rank < active.rank || (spec.rank === active.rank && job.createdAt > active.job.createdAt)) active = { ...spec, job }
  }
  if (active) return { state: active.state, job: active.job }
  if (installedIds.length > 0) return { state: 'installed', modelIds: [...installedIds] }
  const last = matching.filter((job) => job.state === 'failed' || job.state === 'done' || job.state === 'cancelled').sort(newestFirst)[0]
  return last?.state === 'failed' ? { state: 'failed', job: last } : { state: 'available' }
}
