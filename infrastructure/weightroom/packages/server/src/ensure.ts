import { assertSafeLink } from '../../library/src/install.ts'
import type { LibraryApi } from '../../core/src/ports.ts'
import type { Job, ViewLink } from '../../core/src/types.ts'
import type { EnsureItem, EnsureItemResult } from './contract.ts'

/**
 * Makes an ensure manifest's models present, without re-fetching what's already here: each item
 * names a placement (the exact name a workflow loads it by) and, in order, checks whether a
 * record already has that link, whether a file with the same sha256 exists under another link
 * (so it's linked instead of re-downloaded), whether a job is already fetching it, or else starts
 * one. `dryRun` runs the same checks with no side effect, reporting 'linkable'/'missing' instead
 * of actually linking or queuing — AIStudio's conversion pipelines (a pickle turned into
 * safetensors locally, with no download ref) use this to decide whether they need to run.
 */

export function linkEquals(a: ViewLink, b: ViewLink): boolean {
  return a.view === b.view && a.folder === b.folder && a.name === b.name
}

export type EnsureDeps = {
  library: LibraryApi
  /** unfinished download jobs to match against ref+link; pass [] where there's no persisted queue (CLI local mode) */
  pendingDownloads: Job[]
  dryRun: boolean
  /** starts the download for a missing item; never called under dryRun */
  start(item: EnsureItem): Promise<{ jobId?: string; modelId?: string }>
}

export async function ensureItem(item: EnsureItem, deps: EnsureDeps): Promise<EnsureItemResult> {
  if (!item?.link) throw new Error('ensure: each item needs a link')
  assertSafeLink(item.link)
  const ref = item.ref?.trim() || undefined
  if (!ref && !(deps.dryRun && item.sha256)) {
    throw new Error('ensure: ref is required unless dryRun and sha256 are both given')
  }
  const link = item.link

  // (a) present: a record already has exactly this link (and, if given, a file with this
  // sha256 — for asFolder items the link alone is the match, since a folder's own sha256 is null)
  const matches = await deps.library.list({ view: link.view, limit: 100000 })
  for (const summary of matches.items) {
    if (!summary.links.some((l) => linkEquals(l, link))) continue
    if (item.asFolder || !item.sha256) return { ref, link, state: 'present', modelId: summary.id }
    const full = await deps.library.get(summary.id)
    if (full?.files.some((f) => f.sha256 === item.sha256)) return { ref, link, state: 'present', modelId: summary.id }
  }

  // (b) a file with this sha256 exists under a different link: link it instead of fetching again
  const shaRecord = item.sha256 ? await deps.library.findBySha256(item.sha256) : null
  if (shaRecord) {
    if (deps.dryRun) return { ref, link, state: 'linkable', modelId: shaRecord.id }
    const linked = await deps.library.addLink(shaRecord.id, link)
    return { ref, link, state: 'linked', modelId: linked.id }
  }

  // (c) an unfinished download job already targets this ref+link
  const pending = ref
    ? deps.pendingDownloads.find((job) => {
      const params = job.params as { ref?: string; link?: ViewLink }
      return params.ref === ref && params.link != null && linkEquals(params.link, link)
    })
    : undefined
  if (pending) return { ref, link, state: 'queued', jobId: pending.id }

  // (d) nothing here yet
  if (deps.dryRun || !ref) return { ref, link, state: 'missing' }
  const started = await deps.start(item)
  return { ref, link, state: 'queued', ...started }
}
