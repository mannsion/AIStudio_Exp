/**
 * What OpenAI-compatible `/models` listings report (self-hosted servers, Venice,
 * OpenRouter, xAI, …), Google's own listing read into the same shape, and the details
 * pickers and context meters read from them. Model calls themselves run in
 * Conductor (agent turns, infrastructure/conductor/server/agents/).
 */

export type ModelConcurrencyFields = {
  concurrencyLimit?: number
  concurrency_limit?: number
  concurrency?: number
  max_concurrent_requests?: number
  maxConcurrentRequests?: number
  max_concurrent?: number
  maxConcurrent?: number
  max_parallel?: number
  maxParallel?: number
  parallel_slots?: number
  parallelSlots?: number
  slots?: number
  n_parallel?: number
  parallel?: number | boolean
}

export type ModelArchitecture = {
  input_modalities?: string[]
  output_modalities?: string[]
  modality?: string
}

export type ModelLimits = ModelConcurrencyFields & {
  context_length?: number
  context_window?: number
  context?: number
  max_output_tokens?: number
  max_tokens?: number
  output?: number
}

export type LlamaSwapModelMeta = ModelConcurrencyFields & {
  name?: string
  description?: string
  aliases?: string[]
  group?: string
  context_length?: number
  context_window?: number
  max_context_length?: number
  n_ctx?: number
  max_output_tokens?: number
  max_completion_tokens?: number
  max_tokens?: number
  vision?: boolean
  tools?: boolean
  supports_tools?: boolean
  reasoning?: boolean
  thinking?: boolean
  reasoning_efforts?: string[]
  modalities?: { vision?: boolean } | string[]
  architecture?: ModelArchitecture
  capabilities?: OpenAIChatCapabilities | string[]
  supported_parameters?: string[]
  limits?: ModelLimits
  unlisted?: boolean
}

export type OpenAIChatCapabilities = ModelConcurrencyFields & {
  image?: boolean
  vision?: boolean
  video?: boolean
  audio?: boolean
  tools?: boolean
  function_calling?: boolean
  reasoning?: boolean
  thinking?: boolean
  reasoning_efforts?: string[]
}

export type OpenAIChatModel = ModelConcurrencyFields & {
  id: string
  name?: string
  description?: string
  object?: string
  created?: number
  owned_by?: string
  type?: string
  aliases?: string[]
  /** `capabilities.supportsVision` (Venice) is read by `imageInputOf`. */
  model_spec?: Record<string, unknown> & { capabilities?: { supportsFunctionCalling?: unknown; supportsVision?: unknown } }
  /** llama.cpp / llama-swap / llm-gate metadata passed through verbatim on `/v1/models`. */
  meta?: ModelConcurrencyFields & { n_ctx?: number; n_ctx_train?: number; vision?: boolean; llamaswap?: LlamaSwapModelMeta }
  /** OpenRouter-style context length */
  context_length?: number
  /** Custom/self-hosted context window aliases */
  context_window?: number
  max_context_length?: number
  max_model_len?: number
  /** output limits some listings report (OpenRouter: top_provider.max_completion_tokens) */
  max_completion_tokens?: number
  max_output_tokens?: number
  max_tokens?: number
  top_provider?: { max_completion_tokens?: number | null }
  /** OpenRouter-style modality list / string (`"text+image->text"`) */
  architecture?: ModelArchitecture
  /** xAI-style modality list at the top level */
  input_modalities?: string[]
  /** Server-reported modality flags or array (`["text", "image"]`) */
  modalities?: { vision?: boolean } | string[]
  /** Server-reported tool support */
  supports_tools?: boolean
  /** OpenRouter / llama-swap supported parameter names (`"tools"`, `"reasoning"`, `"reasoning_effort"`, …) */
  supported_parameters?: string[]
  /** Top-level reasoning effort levels when reported */
  reasoning_efforts?: string[]
  /** Server-reported capability flags object or string array */
  capabilities?: OpenAIChatCapabilities | string[]
  /** Structured limits object when reported */
  limits?: ModelLimits
}

/** A model of Google's own listing (the Gemini API's `GET models`). */
type GoogleListedModel = { name?: unknown; displayName?: unknown; inputTokenLimit?: unknown; outputTokenLimit?: unknown; supportedGenerationMethods?: unknown }

/**
 * One page of a provider's `/models` answer as OpenAI-shaped models: OpenAI's `data`, or Google's `models` (only the models that
 * answer `generateContent`, ids without `models/`, display name and limits carried over) with the token of its next page.
 */
export function listingPage(body: unknown): { models: OpenAIChatModel[]; next: string | null } {
  const value = (body && typeof body === 'object' ? body : {}) as { data?: unknown; models?: unknown; nextPageToken?: unknown }
  if (Array.isArray(value.data)) return { models: value.data as OpenAIChatModel[], next: null }
  if (!Array.isArray(value.models)) return { models: [], next: null }
  const models = (value.models as GoogleListedModel[]).flatMap((model): OpenAIChatModel[] => {
    const methods = Array.isArray(model?.supportedGenerationMethods) ? model.supportedGenerationMethods : []
    if (typeof model?.name !== 'string' || !methods.includes('generateContent')) return []
    return [{
      id: model.name.replace(/^models\//, ''),
      ...(typeof model.displayName === 'string' ? { model_spec: { name: model.displayName } } : {}),
      ...(typeof model.inputTokenLimit === 'number' ? { context_length: model.inputTokenLimit } : {}),
      ...(typeof model.outputTokenLimit === 'number' ? { max_output_tokens: model.outputTokenLimit } : {}),
    }]
  })
  return { models, next: typeof value.nextPageToken === 'string' && value.nextPageToken ? value.nextPageToken : null }
}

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

const positiveInt = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isInteger(value) && value >= 1 ? value : undefined

function concurrencyIn(record: ModelConcurrencyFields | undefined): number | undefined {
  if (!record || typeof record !== 'object' || Array.isArray(record)) return undefined
  for (const key of CONCURRENCY_KEYS) {
    const found = positiveInt(record[key])
    if (found !== undefined) return found
  }
  if (record.parallel === false) return 1
  return positiveInt(record.parallel)
}

/** Per-model concurrent request limit reported by `/v1/models` metadata (e.g. llama-swap `concurrencyLimit` / `slots` / `max_parallel`). */
export function concurrencyOf(model: OpenAIChatModel): number | undefined {
  const ls = model.meta?.llamaswap
  const lsCaps = ls?.capabilities && !Array.isArray(ls.capabilities) ? ls.capabilities : undefined
  const caps = model.capabilities && !Array.isArray(model.capabilities) ? model.capabilities : undefined
  for (const source of [ls, ls?.limits, lsCaps, model.meta, model.limits, caps, model]) {
    const value = concurrencyIn(source)
    if (value !== undefined) return value
  }
  return undefined
}

/** The model's context window when the server reports one. */
export function contextWindowOf(model: OpenAIChatModel): number | undefined {
  const ls = model.meta?.llamaswap
  const value = model.meta?.n_ctx ?? ls?.n_ctx ?? ls?.context_length ?? ls?.context_window ?? ls?.max_context_length ?? ls?.limits?.context_length ?? ls?.limits?.context_window ?? ls?.limits?.context ?? model.context_length ?? model.context_window ?? model.max_context_length ?? model.max_model_len ?? model.limits?.context_length ?? model.limits?.context_window ?? model.limits?.context ?? model.meta?.n_ctx_train
  return typeof value === 'number' && value > 0 ? value : undefined
}

/** The most the model may write in one answer when the listing says; undefined means the provider's own limit applies. */
export function maxOutputOf(model: OpenAIChatModel): number | undefined {
  const ls = model.meta?.llamaswap
  const value = model.top_provider?.max_completion_tokens ?? model.max_completion_tokens ?? model.max_output_tokens ?? model.max_tokens ?? model.limits?.max_output_tokens ?? model.limits?.max_tokens ?? model.limits?.output ?? ls?.max_completion_tokens ?? ls?.max_output_tokens ?? ls?.max_tokens ?? ls?.limits?.max_output_tokens ?? ls?.limits?.max_tokens ?? ls?.limits?.output
  return typeof value === 'number' && value > 0 ? value : undefined
}

const hasAny = (list: readonly string[], targets: readonly string[]) => {
  const lower = list.map((item) => String(item).toLowerCase())
  return targets.some((target) => lower.includes(target))
}

function modalityStringHasImage(modality: string | undefined): boolean | undefined {
  if (typeof modality !== 'string' || !modality.trim()) return undefined
  const inputSide = modality.split('->')[0] ?? modality
  const parts = inputSide.toLowerCase().split(/[+,\s/]+/).filter(Boolean)
  return parts.length ? parts.includes('image') || parts.includes('vision') : undefined
}

/** Whether the model takes pictures, from what the listing reports. */
export function imageInputOf(model: OpenAIChatModel): boolean | undefined {
  const ls = model.meta?.llamaswap
  const lsModalities = Array.isArray(ls?.modalities) ? ls.modalities : undefined
  const modalities = model.architecture?.input_modalities ?? ls?.architecture?.input_modalities ?? model.input_modalities ?? (Array.isArray(model.modalities) ? model.modalities : undefined) ?? lsModalities
  if (Array.isArray(modalities)) return hasAny(modalities, ['image', 'vision'])
  const fromModalityString = modalityStringHasImage(model.architecture?.modality) ?? modalityStringHasImage(ls?.architecture?.modality)
  if (fromModalityString !== undefined) return fromModalityString
  if (typeof model.model_spec?.capabilities?.supportsVision === 'boolean') return model.model_spec.capabilities.supportsVision
  if (model.modalities && !Array.isArray(model.modalities) && typeof model.modalities.vision === 'boolean') return model.modalities.vision
  if (ls?.modalities && !Array.isArray(ls.modalities) && typeof ls.modalities.vision === 'boolean') return ls.modalities.vision
  if (Array.isArray(model.capabilities)) return hasAny(model.capabilities, ['vision', 'image'])
  if (typeof model.capabilities?.image === 'boolean') return model.capabilities.image
  if (typeof model.capabilities?.vision === 'boolean') return model.capabilities.vision
  if (Array.isArray(ls?.capabilities)) return hasAny(ls.capabilities, ['vision', 'image'])
  if (ls?.capabilities && !Array.isArray(ls.capabilities)) {
    if (typeof ls.capabilities.image === 'boolean') return ls.capabilities.image
    if (typeof ls.capabilities.vision === 'boolean') return ls.capabilities.vision
  }
  if (typeof model.meta?.vision === 'boolean') return model.meta.vision
  if (typeof ls?.vision === 'boolean') return ls.vision
  return undefined
}

/** Whether the model supports tool/function calling, when the listing says. */
export function toolsSupportOf(model: OpenAIChatModel): boolean | undefined {
  const ls = model.meta?.llamaswap
  const spec = model.model_spec?.capabilities?.supportsFunctionCalling
  if (typeof spec === 'boolean') return spec
  if (Array.isArray(model.capabilities)) return hasAny(model.capabilities, ['tools', 'function_calling', 'functions'])
  if (typeof model.capabilities?.tools === 'boolean') return model.capabilities.tools
  if (typeof model.capabilities?.function_calling === 'boolean') return model.capabilities.function_calling
  if (Array.isArray(ls?.capabilities)) return hasAny(ls.capabilities, ['tools', 'function_calling', 'functions'])
  if (ls?.capabilities && !Array.isArray(ls.capabilities)) {
    if (typeof ls.capabilities.tools === 'boolean') return ls.capabilities.tools
    if (typeof ls.capabilities.function_calling === 'boolean') return ls.capabilities.function_calling
  }
  if (typeof model.supports_tools === 'boolean') return model.supports_tools
  if (typeof ls?.tools === 'boolean') return ls.tools
  if (typeof ls?.supports_tools === 'boolean') return ls.supports_tools
  const params = model.supported_parameters ?? ls?.supported_parameters
  if (Array.isArray(params) && hasAny(params, ['tools', 'tool_choice', 'functions'])) return true
  return undefined
}

/** Reasoning/thinking capability and optional effort levels reported by the listing. */
export function reasoningInfoOf(model: OpenAIChatModel): { thinks: boolean; efforts?: string[] } | undefined {
  const caps = model.capabilities && !Array.isArray(model.capabilities) ? model.capabilities : undefined
  const ls = model.meta?.llamaswap
  const lsCaps = ls?.capabilities && !Array.isArray(ls.capabilities) ? ls.capabilities : undefined
  const efforts = [model.reasoning_efforts, caps?.reasoning_efforts, ls?.reasoning_efforts, lsCaps?.reasoning_efforts].find((list) => Array.isArray(list) && list.length > 0)
  if (efforts) return { thinks: true, efforts: efforts.map((item) => String(item).toLowerCase()) }
  if (Array.isArray(model.capabilities)) {
    return hasAny(model.capabilities, ['reasoning', 'thinking']) ? { thinks: true } : undefined
  }
  if (Array.isArray(ls?.capabilities)) {
    return hasAny(ls.capabilities, ['reasoning', 'thinking']) ? { thinks: true } : undefined
  }
  for (const flag of [caps?.reasoning, caps?.thinking, lsCaps?.reasoning, lsCaps?.thinking, ls?.reasoning, ls?.thinking]) {
    if (typeof flag === 'boolean') return { thinks: flag }
  }
  const params = model.supported_parameters ?? ls?.supported_parameters
  if (Array.isArray(params) && hasAny(params, ['reasoning', 'reasoning_effort', 'include_reasoning'])) return { thinks: true }
  return undefined
}

/** `meta.llamaswap` (and top-level `aliases`) metadata trimmed to the display fields pickers and cards show. */
export function llamaSwapMetaOf(model: OpenAIChatModel): { name?: string; description?: string; aliases?: string[]; group?: string } | undefined {
  const ls = model.meta?.llamaswap
  const name = typeof ls?.name === 'string' && ls.name.trim() ? ls.name.trim() : undefined
  const description = typeof ls?.description === 'string' && ls.description.trim() ? ls.description.trim() : undefined
  const rawAliases = [...(Array.isArray(ls?.aliases) ? ls.aliases : []), ...(Array.isArray(model.aliases) ? model.aliases : [])]
  const aliases = [...new Set(rawAliases.map((item) => String(item).trim()).filter((item) => item.length > 0 && item !== model.id))]
  const group = typeof ls?.group === 'string' && ls.group.trim() ? ls.group.trim() : undefined
  if (!name && !description && !aliases.length && !group) return undefined
  return { ...(name ? { name } : {}), ...(description ? { description } : {}), ...(aliases.length ? { aliases } : {}), ...(group ? { group } : {}) }
}

/** Finds a listed model by canonical id or any of its declared `llama-swap` aliases. */
export function findListedModel(models: readonly OpenAIChatModel[], modelId: string): OpenAIChatModel | undefined {
  const exact = models.find((entry) => entry.id === modelId)
  if (exact) return exact
  return models.find((entry) => llamaSwapMetaOf(entry)?.aliases?.includes(modelId))
}

/** Formats a token context window concisely (`1048576` -> `1M`, `131072` -> `131k`, `512` -> `512`). */
export function formatContextLength(tokens: number): string {
  if (tokens >= 1_000_000) {
    const millions = tokens >= 1_000_000 && tokens <= 1_060_000 ? 1 : Math.round((tokens / 1_000_000) * 10) / 10
    return `${millions}M`
  }
  if (tokens >= 1000) return `${Math.round(tokens / 1000)}k`
  return String(tokens)
}

/** A short description for model pickers, from what the listing reports. */
export function describeModel(model: OpenAIChatModel): string | undefined {
  const spec = model.model_spec as { name?: unknown } | undefined
  const ls = llamaSwapMetaOf(model)
  const parts: string[] = []
  const displayName = [model.name, ls?.name, spec?.name].find((value): value is string => typeof value === 'string' && value.trim().length > 0)?.trim()
  if (displayName && displayName !== model.id) parts.push(displayName)
  const context = contextWindowOf(model)
  if (context) parts.push(`${formatContextLength(context)} context`)
  const concurrency = concurrencyOf(model)
  if (concurrency !== undefined) parts.push(concurrency === 1 ? '1 at a time' : `${concurrency} concurrent`)
  if (imageInputOf(model) === true) parts.push('vision')
  if (reasoningInfoOf(model)?.thinks === true) parts.push('reasoning')
  if (toolsSupportOf(model) === false) parts.push('no tool calling')
  if (ls?.group) parts.push(`group: ${ls.group}`)
  if (ls?.aliases?.length) parts.push(`aliases: ${ls.aliases.join(', ')}`)
  return parts.length ? parts.join(' · ') : undefined
}
