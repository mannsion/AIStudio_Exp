import { formatBytes } from '../../lib/utils'
import type { WeightroomClient as NativeWeightroomClient } from '../../../../../infrastructure/weightroom/packages/client/mod'
import type { CacheInfo, CivitaiSort, Job, Kind, ModelDetail, SearchHit, SourceId } from '../../../../../infrastructure/weightroom/packages/core/src/types'
import { sourceModelKey } from '../../../../../infrastructure/weightroom/packages/core/src/references'
import type { AppPolicies } from '../../lib/policies/schema'
import { cardText, pageExamples, type PageExample } from './model-docs'

/**
 * The model store as an agent uses it (the image agent's model scout): Weightroom's search over Civitai and the Hugging
 * Face Hub narrowed to exact families (the engine core's lines and roles, never Weightroom's target-acceptance internals),
 * a model's page with its versions, example prompts and settings and which engine targets its files fit, and a download
 * followed to the end. Searches and pages are answered by Weightroom's source cache while fresh and wait their turn at its
 * request gate otherwise; Weightroom itself stays unchanged.
 */

/** The Weightroom Browse route of a model page (`civitai/376130`), for showing what an agent looked at. */
export const storePage = (source: SourceId, id: string) => `${source}/${id}`

/** How an agent names a store model: `civitai:257749`, `hf:org/repo`. */
export const storeRef = (source: SourceId, id: string) => `${source}:${id}`

/** A store model's source and id from its ref; null when it is not one. */
export function parseStoreRef(text: string): { source: SourceId; id: string } | null {
  const match = /^(civitai|hf):(\S+)$/.exec(text.trim())
  return match ? { source: match[1] as SourceId, id: match[2] } : null
}

export type StoreSearch = {
  source: SourceId
  query: string
  /** exact Weightroom families to search (the session's line, src/plugins/image-edit/make/domain/scout.ts) */
  families: string[]
  /** Civitai's base model labels of those families, so Civitai is asked for exactly them */
  baseModels: string[]
  kinds: Kind[]
  sort?: CivitaiSort
  period?: 'Day' | 'Week' | 'Month' | 'Year' | 'AllTime'
  limit: number
  /** include adult content */
  nsfw: boolean
  /** a previous page's `next` */
  cursor?: string
}

/** One page of a store search, and when the source gave it (Weightroom's source cache). */
/** `restarted`: the cursor given was a page marker of another search, so these are this search's first results. */
export async function searchStore(client: NativeWeightroomClient, search: StoreSearch, signal?: AbortSignal): Promise<{ hits: SearchHit[]; next: string | null; cache?: CacheInfo; restarted?: boolean }> {
  // Weightroom's generic `family` (descendants included) and `kind` params map to each source's own terms; Civitai's
  // base models are passed too, so the search covers exactly these families and not their descendants
  const common = { ...(search.query ? { q: search.query } : {}), family: search.families, kind: search.kinds, nsfw: search.nsfw, limit: search.limit, ...(search.cursor ? { cursor: search.cursor } : {}) }
  const page = search.source === 'civitai'
    ? await client.search({
      source: 'civitai', ...common, ...(search.baseModels.length ? { baseModels: search.baseModels } : {}),
      // no sort ranks words by relevance (Civitai's best match); a sort ranks everything that matches by it
      ...(search.sort ? { sort: search.sort } : search.query ? {} : { sort: 'Highest Rated' as const }), ...(search.period ? { period: search.period } : {}),
    }, signal)
    : await client.search({ source: 'hf', ...common, task: 'text-to-image' }, signal)
  return { hits: page.hits.slice(0, search.limit), next: page.next, ...(page.cache ? { cache: page.cache } : {}), ...(page.restarted ? { restarted: true } : {}) }
}

/** The source model keys (`sourceModelKey`) the library has installed; empty when it cannot say. */
export async function installedKeys(client: NativeWeightroomClient, signal?: AbortSignal): Promise<Set<string>> {
  return await client.installed(signal).then((sources) => new Set(Object.keys(sources.models)), () => new Set<string>())
}

/** The key `installedKeys` holds a store model under. */
export const installedKey = (source: SourceId, id: string) => sourceModelKey(source, id)

/**
 * A store model's page for the model scout, in the same shape an installed model's page has (model-docs.ts): the whole
 * page text (Weightroom's composed card: the description, every version's notes, details), the versions with their base
 * model and trigger words, every distinct example prompt with its settings and LoRAs (up to `pageExamples`), and for the
 * version read which engines its files fit and whether the library has it. Never paged: one call reads the page.
 */
export type StoreModelPage = {
  source: SourceId; id: string; name: string; kind: string | null; family: string | null; creator: string | null; url: string
  tags: string[]; nsfw: boolean; downloads: number | null; rating: number | null; page: string
  text: string
  versions: { id: string; name: string; baseModel: string | null; family: string | null; kind: string | null; triggerWords: string[]; published: string | null; size: number | null; earlyAccess: boolean }[]
  examples: PageExample[]
  more_examples?: number
  /** For the version read (the newest unless one was asked for): which engine targets its files fit, and whether the library has it. */
  version: { id: string; ref: string; fits: { target: string; level: string; reason: string }[]; installed: boolean; error?: string } | null
}

export async function readStorePage(client: NativeWeightroomClient, source: SourceId, id: string, policies: AppPolicies['models'], options: { version?: string; signal?: AbortSignal } = {}): Promise<StoreModelPage> {
  const detail: ModelDetail = await client.sourceModel(source, id, options.signal)
  const version = (options.version ? detail.versions.find((item) => item.id === options.version) : undefined) ?? detail.versions[0]
  const all = pageExamples([...(version?.images ?? []), ...(detail.gallery ?? [])])
  const examples = all.slice(0, policies.pageExamples)
  let fit: StoreModelPage['version'] = null
  if (version) {
    const ref = `${source}:${id}@${version.id}`
    // the page is still worth reading when its files cannot be resolved; the fit says why it is unknown
    const preview = await client.resolve({ ref }, options.signal).catch((error: unknown) => error instanceof Error ? error : new Error(String(error)))
    fit = preview instanceof Error
      ? { id: version.id, ref, fits: [], installed: false, error: `Its files could not be resolved: ${preview.message}` }
      : { id: version.id, ref, fits: preview.fits.map((item) => ({ target: item.target, level: item.level, reason: item.reason })), installed: Object.keys(preview.installed).length > 0 }
  }
  return {
    source, id, name: detail.name, kind: detail.kind, family: detail.family, creator: detail.creator?.name ?? null, url: detail.url,
    tags: detail.tags, nsfw: detail.nsfw, downloads: detail.stats?.downloads ?? null, rating: detail.stats?.rating ?? null, page: storePage(source, id),
    text: cardText(detail.card ?? detail.description ?? ''),
    versions: detail.versions.map((item) => ({
      id: item.id, name: item.name, baseModel: item.baseModel ?? null, family: item.family, kind: item.kind, triggerWords: item.triggerWords,
      published: item.publishedAt ?? null, size: item.files.reduce((largest, file) => Math.max(largest, file.size ?? 0), 0) || null, earlyAccess: Boolean(item.earlyAccess),
    })),
    examples, ...(all.length > examples.length ? { more_examples: all.length - examples.length } : {}),
    version: fit,
  }
}

/** A download that stopped moving: its job is left in the model library (Models › Downloads), the agent is told. */
export class DownloadStalledError extends Error {
  constructor(readonly job: Job, minutes: number) {
    super(`The download made no progress for ${minutes} minutes (${downloadProgress(job)}). It is still listed in Models › Downloads, where it can be resumed or cancelled.`)
    this.name = 'DownloadStalledError'
  }
}

/**
 * Download one version and follow it to the end, reporting progress; stopping (`signal`) cancels the job. A job that
 * makes no progress (bytes, stage or state) for `stallMs` ends the wait with DownloadStalledError instead of spinning
 * forever. Returns the finished job (its `modelIds` are the library records it made or touched).
 */
export async function downloadFromStore(client: NativeWeightroomClient, input: { ref: string; title: string; files?: string[] }, onProgress: (job: Job) => void, signal: AbortSignal, options: { pollMs?: number; stallMs: number; now?: () => number }): Promise<Job> {
  const pollMs = options.pollMs ?? 1500
  const now = options.now ?? Date.now
  let job = await client.download({ ref: input.ref, title: input.title, ...(input.files?.length ? { files: input.files } : {}) })
  const cancel = () => { void client.jobAction(job.id, 'cancel').catch(() => {}) }
  signal.addEventListener('abort', cancel, { once: true })
  const mark = (item: Job) => `${item.state}|${item.progress.stage}|${item.progress.bytesDone}|${item.progress.filesDone}`
  let seen = mark(job)
  let movedAt = now()
  try {
    while (job.state === 'queued' || job.state === 'running' || job.state === 'paused') {
      onProgress(job)
      await new Promise((resolve) => setTimeout(resolve, pollMs))
      signal.throwIfAborted()
      job = await client.job(job.id)
      if (mark(job) !== seen) { seen = mark(job); movedAt = now() }
      else if (now() - movedAt > options.stallMs) throw new DownloadStalledError(job, Math.round(options.stallMs / 60000))
    }
    onProgress(job)
    return job
  } finally {
    signal.removeEventListener('abort', cancel)
  }
}

const STAGES: Record<string, string> = {
  queued: 'Queued', resolving: 'Resolving', preflight: 'Checking the file', hashing: 'Hashing', downloading: 'Downloading',
  verifying: 'Verifying', publishing: 'Publishing', linking: 'Linking', done: 'Done',
}

/** "Downloading · 120 MB of 231 MB · 38 MB/s · 1m 12s left", "Queued in the model library", "Paused" for a download job. */
export function downloadProgress(job: Job): string {
  if (job.state === 'queued') return 'Queued in the model library (waiting for other downloads)'
  if (job.state === 'paused') return 'Paused in the model library'
  const { bytesDone, bytesTotal, speed, eta, stage } = job.progress
  const parts: string[] = [STAGES[stage] ?? stage]
  if (bytesTotal) parts.push(`${formatBytes(bytesDone)} of ${formatBytes(bytesTotal)}`)
  if (speed > 0) parts.push(`${formatBytes(speed)}/s`)
  if (eta && eta > 0) parts.push(`${eta >= 60 ? `${Math.floor(eta / 60)}m ${String(Math.round(eta % 60)).padStart(2, '0')}s` : `${Math.round(eta)}s`} left`)
  return parts.join(' · ')
}
