import { serviceEndpoint } from '~/server/services/connections'
import type { MergeAnalysisResult, MergeReport, MergeResidency, MergeWorker } from '../../contracts/merge'

/**
 * The merge engine's own routes (the `model_merge` node pack in ComfyUI: /aistudio/merge/cache, /drop, /report/<key>, /analysis/<key>) on one
 * worker, reached through the gateway like ComfyUI's API. Every call is tolerant: an engine that is stopped or too old to
 * have the routes answers null, never an error (the page shows "engine not running" instead).
 */

/** The cache as the node pack reports it (bytes; epoch seconds). */
export type EngineCache = {
  budget: number; reserve: number; used: number; available: number
  entries: { key: string; tag: string; label: string; kind: string; arch: string; bytes: number; created: number; last_used: number; hits: number; preview: 'int8' | 'full'; components: string[] }[]
}

const TIMEOUT = 8_000
/** An analysis result lists every tensor of a model: it may be megabytes. */
const ANALYSIS_TIMEOUT = 60_000

async function call<T>(worker: MergeWorker, path: string, init: RequestInit = {}, timeout = TIMEOUT): Promise<T | null> {
  try {
    const base = await serviceEndpoint(worker)
    const response = await fetch(`${base}/aistudio/merge/${path}`, { ...init, signal: AbortSignal.timeout(timeout), headers: { 'content-type': 'application/json' } })
    return response.ok ? await response.json() as T : null
  } catch {
    return null
  }
}

export const engineCache = (worker: MergeWorker) => call<EngineCache>(worker, 'cache')

/** Drops merged models from the engine's RAM by key, tag or all; null when the engine did not answer. */
export const engineDrop = (worker: MergeWorker, what: { keys: string[] } | { tags: string[] } | { all: true }) =>
  call<{ dropped: number; freed: number }>(worker, 'drop', { method: 'POST', body: JSON.stringify(what) })

/** The report of a merge by its key (kept by the engine for the last 256 keys), as the page shows it. */
export async function engineReport(worker: MergeWorker, key: string): Promise<MergeReport | null> {
  const report = await call<Partial<MergeReport> & { seconds?: number; bytes?: number }>(worker, `report/${encodeURIComponent(key)}`)
  if (!report) return null
  return {
    key, worker, bytes: report.bytes ?? 0, tensors: report.tensors ?? 0, merged: report.merged ?? 0, copied: report.copied ?? 0, seconds: report.seconds ?? 0,
    warnings: report.warnings ?? [], dequantized: report.dequantized ?? [], preview: report.preview ?? 'full', kept: report.kept ?? false, device: report.device ?? '',
  }
}

/** The result of an analysis by its key (kept by the engine for the last 64), as the contracts' result types; null when the engine does not have it. */
export const analysisResult = (worker: MergeWorker, key: string) =>
  call<MergeAnalysisResult>(worker, `analysis/${encodeURIComponent(key)}`, {}, ANALYSIS_TIMEOUT)

/** Live RAM residency of a worker, with each entry matched to its experiment and candidate by the tag `<experiment>/<candidate>`. */
export async function residencyOf(worker: MergeWorker, hostAvailable = 0): Promise<MergeResidency> {
  const cache = await engineCache(worker)
  if (!cache) return { worker, available: false, budget: 0, reserve: 0, used: 0, hostAvailable, entries: [] }
  return {
    worker, available: true, budget: cache.budget, reserve: cache.reserve, used: cache.used, hostAvailable: cache.available,
    entries: cache.entries.map((entry) => {
      const [experiment, candidate] = entry.tag.split('/')
      return { key: entry.key, tag: entry.tag, label: entry.label, bytes: entry.bytes, lastUsed: entry.last_used, preview: entry.preview, experiment: experiment || null, candidate: candidate || null }
    }),
  }
}
