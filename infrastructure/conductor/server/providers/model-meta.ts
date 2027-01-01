/**
 * Pure parsers for `/v1/models` metadata and gateway response headers (`llm-gate` / `llama-swap`).
 * Extracts per-model concurrent request limits, alias -> canonical model mappings, and `x-llm-gate-pool-size`.
 */

const CONCURRENCY_KEYS = [
  'concurrencyLimit',
  'concurrency_limit',
  'concurrency',
  'max_concurrent_requests',
  'maxConcurrentRequests',
  'max_concurrent',
  'maxConcurrent',
  'max_parallel',
  'maxParallel',
  'parallel_slots',
  'parallelSlots',
  'slots',
  'n_parallel',
] as const

export type ParsedModelsMetadata = {
  /** Canonical model id -> per-box concurrent request limit declared in `/v1/models` metadata. */
  concurrency: Map<string, number>
  /** Alias -> canonical model id (from `meta.llamaswap.aliases` or top-level `aliases`). */
  aliases: Map<string, string>
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : undefined
}

function positiveInt(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isInteger(value) && value >= 1 ? value : undefined
}

function concurrencyIn(record: Record<string, unknown> | undefined): number | undefined {
  if (!record) return undefined
  for (const key of CONCURRENCY_KEYS) {
    const found = positiveInt(record[key])
    if (found !== undefined) return found
  }
  const parallel = record.parallel
  if (parallel === false) return 1
  return positiveInt(parallel)
}

/** Per-box concurrent request limit reported on one `/v1/models` object, or undefined when not declared. */
export function modelConcurrencyOf(item: unknown): number | undefined {
  const model = asRecord(item)
  if (!model) return undefined
  const meta = asRecord(model.meta)
  const ls = asRecord(meta?.llamaswap)
  for (const source of [ls, asRecord(ls?.limits), asRecord(ls?.capabilities), meta, asRecord(model.limits), asRecord(model.capabilities), model]) {
    const value = concurrencyIn(source)
    if (value !== undefined) return value
  }
  return undefined
}

function aliasesOf(item: unknown): string[] {
  const model = asRecord(item)
  if (!model) return []
  const meta = asRecord(model.meta)
  const ls = asRecord(meta?.llamaswap)
  const raw = [...(Array.isArray(ls?.aliases) ? ls.aliases : []), ...(Array.isArray(model.aliases) ? model.aliases : [])]
  return [...new Set(raw.map((entry) => typeof entry === 'string' ? entry.trim() : '').filter(Boolean))]
}

/** Parses an OpenAI-compatible `/v1/models` JSON response into canonical per-model concurrency limits and aliases. */
export function parseModelsMetadata(body: string | unknown): ParsedModelsMetadata {
  const concurrency = new Map<string, number>()
  const aliases = new Map<string, string>()
  let parsed: unknown = body
  if (typeof body === 'string') {
    try { parsed = JSON.parse(body) } catch { return { concurrency, aliases } }
  }
  const data = asRecord(parsed)?.data
  if (!Array.isArray(data)) return { concurrency, aliases }
  for (const item of data) {
    const model = asRecord(item)
    const id = typeof model?.id === 'string' ? model.id.trim() : ''
    if (!id) continue
    const limit = modelConcurrencyOf(model)
    if (limit !== undefined) concurrency.set(id, limit)
    for (const alias of aliasesOf(model)) {
      if (alias !== id && !aliases.has(alias)) aliases.set(alias, id)
    }
  }
  return { concurrency, aliases }
}

/** Parses `x-llm-gate-pool-size` (healthy backend count reported by llm-gate on every authenticated `/v1/*` response). */
export function parsePoolSize(headers: Headers): number | null {
  const raw = headers.get('x-llm-gate-pool-size')?.trim()
  if (!raw || !/^\d+$/.test(raw)) return null
  const parsed = Number(raw)
  return Number.isSafeInteger(parsed) && parsed >= 0 ? parsed : null
}

export type ProviderModelMeta = {
  concurrency: ReadonlyMap<string, number>
  aliases: ReadonlyMap<string, string>
  /** Last reported `x-llm-gate-pool-size` (healthy backends), or null when the server does not send it. */
  poolSize: number | null
}

/** Canonical model id, resolving any declared `llama-swap` alias. */
export function canonicalModelId(model: string | undefined, meta?: Pick<ProviderModelMeta, 'aliases'>): string | undefined {
  if (!model) return undefined
  return meta?.aliases.get(model) ?? model
}

/**
 * Effective concurrent request limit for one model on a `modelConcurrency` provider:
 * - When `/v1/models` metadata declares a per-box slot limit for the model: `perBox * boxes` (`boxes = max(1, poolSize ?? 1)`).
 * - When metadata declares none for that model: `max(1, poolSize ?? fallback)` so single-box models stay safe while multi-box pools scale.
 */
export function effectiveModelLimit(input: { model: string | undefined; meta?: ProviderModelMeta; fallback?: number }): number {
  const boxes = input.meta?.poolSize !== null && input.meta?.poolSize !== undefined ? Math.max(1, input.meta.poolSize) : null
  const canonical = canonicalModelId(input.model, input.meta)
  const perBox = canonical ? input.meta?.concurrency.get(canonical) : undefined
  if (perBox !== undefined) return perBox * (boxes ?? 1)
  if (boxes !== null) return boxes
  return Math.max(1, input.fallback ?? 1)
}
