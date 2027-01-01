/**
 * Search vocabularies, per source (data; docs/design.md §6). Civitai and Hugging Face are searched
 * in their own words — Civitai by model type, base model, period and creator; the Hub by task,
 * library, base-model relation and parameter size — so each source has its own query shape
 * (`CivitaiSearchQuery`, `HfSearchQuery`) and its own lists here. Sources publish most of these
 * lists themselves (Civitai's `GET /api/v1/enums`, the Hub's `GET /api/models-tags-by-type`); the
 * server reads them live (`Source.vocabulary`) and these tables give their labels, their grouping
 * and a fallback when the source can't be reached.
 *
 * Values checked live 2026-10-05 (public, no key): Civitai's validation errors list the accepted
 * `sort`, `period` and `checkpointType` values; `/api/v1/enums` the model types and base models;
 * the Hub's `/api/models` accepts `filter=base_model:<relation>:<repo>`, `filter=license:<id>`,
 * library tags as `filter`, `num_parameters=min:1B,max:3B`, and only descending sorts.
 */

import { familyFromCivitaiBaseModel, FAMILIES, getFamily } from './families.ts'
import { KINDS, kindFromCivitaiType } from './kinds.ts'
import { compatibleFamilies } from './targets.ts'
import type {
  CatalogQuery, CivitaiPeriod, CivitaiSearchQuery, CivitaiSort, Family, HfRelation, HfSearchQuery, HfSort, Kind,
  ModelScopeSearchQuery, ModelScopeSort, SearchQuery, SourceId, SourceVocabulary, VocabularyEntry,
} from './types.ts'

// --- Civitai -----------------------------------------------------------------------------------

/** Civitai's model types (`ModelType` in `/api/v1/enums`), with labels and the groups the browser shows. */
export const CIVITAI_TYPES: VocabularyEntry[] = [
  { id: 'Checkpoint', label: 'Checkpoint', group: 'Models' },
  { id: 'UNet', label: 'Diffusion model (UNet)', group: 'Models' },
  { id: 'LORA', label: 'LoRA', group: 'Adapters' },
  { id: 'LoCon', label: 'LyCORIS (LoCon)', group: 'Adapters' },
  { id: 'DoRA', label: 'DoRA', group: 'Adapters' },
  { id: 'TextualInversion', label: 'Embedding', group: 'Adapters' },
  { id: 'Hypernetwork', label: 'Hypernetwork', group: 'Adapters' },
  { id: 'AestheticGradient', label: 'Aesthetic gradient', group: 'Adapters' },
  { id: 'VAE', label: 'VAE', group: 'Components' },
  { id: 'TextEncoder', label: 'Text encoder', group: 'Components' },
  { id: 'CLIP', label: 'CLIP', group: 'Components' },
  { id: 'CLIPVision', label: 'CLIP vision', group: 'Components' },
  { id: 'Controlnet', label: 'ControlNet', group: 'Components' },
  { id: 'Upscaler', label: 'Upscaler', group: 'Components' },
  { id: 'MotionModule', label: 'Motion module', group: 'Components' },
  { id: 'Detection', label: 'Detection', group: 'Components' },
  { id: 'LLM', label: 'LLM', group: 'Language' },
  { id: 'VisionLanguage', label: 'Vision-language', group: 'Language' },
  { id: 'Poses', label: 'Poses', group: 'Other' },
  { id: 'Wildcards', label: 'Wildcards', group: 'Other' },
  { id: 'Workflows', label: 'Workflows', group: 'Other' },
  { id: 'ComfyWorkflows', label: 'ComfyUI workflows', group: 'Other' },
  { id: 'Other', label: 'Other', group: 'Other' },
]

export const CIVITAI_SORTS: { id: CivitaiSort; label: string }[] = [
  { id: 'Highest Rated', label: 'Highest rated' },
  { id: 'Most Downloaded', label: 'Most downloaded' },
  { id: 'Most Liked', label: 'Most liked' },
  { id: 'Most Collected', label: 'Most collected' },
  { id: 'Most Discussed', label: 'Most discussed' },
  { id: 'Most Images', label: 'Most images' },
  { id: 'Newest', label: 'Newest' },
  { id: 'Oldest', label: 'Oldest' },
]

/** The window Civitai ranks over (its default is all time). */
export const CIVITAI_PERIODS: { id: CivitaiPeriod; label: string }[] = [
  { id: 'AllTime', label: 'All time' },
  { id: 'Year', label: 'Past year' },
  { id: 'Month', label: 'Past month' },
  { id: 'Week', label: 'Past week' },
  { id: 'Day', label: 'Past day' },
]

export const CIVITAI_CHECKPOINT_TYPES: { id: NonNullable<CivitaiSearchQuery['checkpointType']>; label: string }[] = [
  { id: 'Trained', label: 'Trained' },
  { id: 'Merge', label: 'Merge' },
]

/** Every base model label weightroom maps to a family — the base-model list when Civitai's own can't be read. */
export const CIVITAI_BASE_MODELS_FALLBACK: string[] = FAMILIES.flatMap((family) => family.aliases.civitaiBaseModel ?? [])

/** Civitai's types as browser entries: known types in table order with their labels, unknown ones (new on Civitai) under Other. */
export function civitaiTypeEntries(types: readonly string[]): VocabularyEntry[] {
  const offered = new Set(types)
  const known = CIVITAI_TYPES.filter((entry) => offered.has(entry.id))
  const unknown = types.filter((type) => !CIVITAI_TYPES.some((entry) => entry.id === type)).map((id) => ({ id, label: id, group: 'Other' }))
  return [...known, ...unknown]
}

/** Civitai `types` values for a weightroom `Kind` (e.g. lora → LORA, LoCon, DoRA); `[]` when Civitai has none. */
export function civitaiTypesForKind(kind: Kind): string[] {
  return CIVITAI_TYPES.map((entry) => entry.id).filter((type) => kindFromCivitaiType(type)?.kind === kind)
}

/**
 * Civitai `types` to look under for models of a weightroom `Kind`. Civitai lists most bare diffusion models (fp8 Flux and
 * Krea 2 denoisers) as `Checkpoint`, so finding a diffusion model looks there as well as under `UNet`.
 */
export function civitaiTypesToFind(kind: Kind): string[] {
  const types = civitaiTypesForKind(kind)
  return kind === 'diffusion-model' ? ['Checkpoint', ...types.filter((type) => type !== 'Checkpoint')] : types
}

/** Civitai `baseModels` labels for a family and, with `lineage`, every family under it. */
export function civitaiBaseModelsForFamily(familyId: string, options: { lineage?: boolean } = {}): string[] {
  const ids = options.lineage ? [familyId, ...descendantsOf(familyId)] : [familyId]
  return ids.flatMap((id) => getFamily(id)?.aliases.civitaiBaseModel ?? [])
}

/**
 * The Civitai base models compatible with the chosen ones for the chosen types (`compatibleFamilies`): MiniMax H3 Image with
 * LoRA adds MiniMax H3. Without types, every kind's. Never one already chosen.
 */
export function compatibleCivitaiBaseModels(baseModels: readonly string[], types: readonly string[]): string[] {
  const kinds = [...new Set(types.flatMap((type) => kindFromCivitaiType(type)?.kind ?? []))]
  const found = new Set<string>()
  for (const label of baseModels) {
    const family = familyFromCivitaiBaseModel(label)
    if (!family) continue
    const others = kinds.length ? kinds.flatMap((kind) => compatibleFamilies(family, kind)) : compatibleFamilies(family)
    for (const other of others) for (const base of civitaiBaseModelsForFamily(other, { lineage: true })) if (!baseModels.includes(base)) found.add(base)
  }
  return [...found]
}

/** One family's place in the base-model filter: its own labels and its whole lineage's. */
export type BaseModelGroup = {
  /** family id; null for the base models weightroom knows no family for */
  family: string | null
  label: string
  /** depth in the family tree (0: a root lineage) */
  depth: number
  /** this family's own base model labels, in the order given */
  baseModels: string[]
  /** this family's and all its descendants' labels: what choosing the whole lineage selects */
  lineage: string[]
}

function descendantsOf(familyId: string, families: readonly Family[] = FAMILIES): string[] {
  const children = families.filter((family) => family.parent === familyId).map((family) => family.id)
  return children.flatMap((child) => [child, ...descendantsOf(child, families)])
}

/**
 * Civitai's base models arranged by weightroom's family tree (SDXL › Illustrious › NoobAI, SDXL ›
 * Pony, Flux.1 › Flux.1 D, …), depth-first in `FAMILIES` order; a family appears when it or a
 * descendant has a label. Labels with no family come last, under "Other base models".
 */
export function groupCivitaiBaseModels(labels: readonly string[], families: readonly Family[] = FAMILIES): BaseModelGroup[] {
  const own = new Map<string, string[]>()
  const unmapped: string[] = []
  for (const label of labels) {
    const family = familyFromCivitaiBaseModel(label)
    if (family && families.some((item) => item.id === family)) own.set(family, [...(own.get(family) ?? []), label])
    else unmapped.push(label)
  }
  const groups: BaseModelGroup[] = []
  const visit = (family: Family, depth: number): string[] => {
    const at = groups.length
    const children = families.filter((item) => item.parent === family.id)
    const mine = own.get(family.id) ?? []
    const below: string[] = []
    const placeholder: BaseModelGroup = { family: family.id, label: family.label, depth, baseModels: mine, lineage: [] }
    groups.push(placeholder)
    for (const child of children) below.push(...visit(child, depth + 1))
    const lineage = [...mine, ...below]
    if (lineage.length === 0) groups.splice(at, 1)
    else placeholder.lineage = lineage
    return lineage
  }
  for (const root of families.filter((family) => !family.parent || !families.some((item) => item.id === family.parent))) visit(root, 0)
  if (unmapped.length) groups.push({ family: null, label: 'Other base models', depth: 0, baseModels: unmapped, lineage: unmapped })
  return groups
}

// --- Hugging Face ------------------------------------------------------------------------------

export const HF_SORTS: { id: HfSort; label: string }[] = [
  { id: 'trendingScore', label: 'Trending' },
  { id: 'downloads', label: 'Most downloaded' },
  { id: 'likes', label: 'Most liked' },
  { id: 'lastModified', label: 'Recently updated' },
  { id: 'createdAt', label: 'Newest' },
]

/** How a repo relates to its base model, as the Hub tags it (`base_model:<relation>:<repo>`). */
export const HF_RELATIONS: { id: HfRelation; label: string; plural: string }[] = [
  { id: 'finetune', label: 'Fine-tune', plural: 'Fine-tunes' },
  { id: 'adapter', label: 'Adapter', plural: 'Adapters' },
  { id: 'quantized', label: 'Quantization', plural: 'Quantizations' },
  { id: 'merge', label: 'Merge', plural: 'Merges' },
]

/** Parameter-size buckets the Hub's `num_parameters=min:…,max:…` filter takes. */
export const HF_PARAMETER_BUCKETS: { id: string; label: string; min?: string; max?: string }[] = [
  { id: 'lt1b', label: '< 1B', max: '1B' },
  { id: '1-3b', label: '1–3B', min: '1B', max: '3B' },
  { id: '3-9b', label: '3–9B', min: '3B', max: '9B' },
  { id: '9-16b', label: '9–16B', min: '9B', max: '16B' },
  { id: '16-40b', label: '16–40B', min: '16B', max: '40B' },
  { id: '40-120b', label: '40–120B', min: '40B', max: '120B' },
  { id: 'gt120b', label: '> 120B', min: '120B' },
]

/** The Hub's task groups (`subType` in its tag list), in the order weightroom cares about them. */
export const HF_TASK_GROUPS: { id: string; label: string }[] = [
  { id: 'cv', label: 'Image, video and 3D' },
  { id: 'multimodal', label: 'Multimodal' },
  { id: 'nlp', label: 'Text' },
  { id: 'audio', label: 'Audio' },
  { id: 'tabular', label: 'Tabular' },
  { id: 'rl', label: 'Reinforcement learning' },
  { id: 'other', label: 'Other' },
]

/** The tasks most relevant to weightroom's targets — the task list when the Hub's own can't be read. */
export const HF_TASKS_FALLBACK: VocabularyEntry[] = [
  { id: 'text-to-image', label: 'Text-to-Image', group: 'cv' },
  { id: 'image-to-image', label: 'Image-to-Image', group: 'cv' },
  { id: 'text-to-video', label: 'Text-to-Video', group: 'cv' },
  { id: 'image-to-video', label: 'Image-to-Video', group: 'cv' },
  { id: 'image-to-3d', label: 'Image-to-3D', group: 'cv' },
  { id: 'text-to-3d', label: 'Text-to-3D', group: 'cv' },
  { id: 'depth-estimation', label: 'Depth Estimation', group: 'cv' },
  { id: 'image-segmentation', label: 'Image Segmentation', group: 'cv' },
  { id: 'object-detection', label: 'Object Detection', group: 'cv' },
  { id: 'image-text-to-text', label: 'Image-Text-to-Text', group: 'multimodal' },
  { id: 'image-text-to-image', label: 'Image-Text-to-Image', group: 'multimodal' },
  { id: 'any-to-any', label: 'Any-to-Any', group: 'multimodal' },
  { id: 'text-generation', label: 'Text Generation', group: 'nlp' },
  { id: 'feature-extraction', label: 'Feature Extraction', group: 'nlp' },
  { id: 'sentence-similarity', label: 'Sentence Similarity', group: 'nlp' },
  { id: 'text-to-speech', label: 'Text-to-Speech', group: 'audio' },
  { id: 'text-to-audio', label: 'Text-to-Audio', group: 'audio' },
  { id: 'automatic-speech-recognition', label: 'Automatic Speech Recognition', group: 'audio' },
]

/**
 * Libraries that matter for weightroom's targets, offered first (the Hub filters them as tags):
 * diffusers pipelines and ComfyUI-style single files for image models, transformers and GGUF for
 * LLMs, LoRA/PEFT adapters.
 */
export const HF_FEATURED_LIBRARIES: VocabularyEntry[] = [
  { id: 'diffusers', label: 'Diffusers', group: 'Common' },
  { id: 'diffusion-single-file', label: 'Single file (ComfyUI)', group: 'Common' },
  { id: 'gguf', label: 'GGUF', group: 'Common' },
  { id: 'transformers', label: 'Transformers', group: 'Common' },
  { id: 'qwen-tts', label: 'Qwen-TTS', group: 'Common' },
  { id: 'safetensors', label: 'Safetensors', group: 'Common' },
  { id: 'lora', label: 'LoRA', group: 'Common' },
  { id: 'peft', label: 'PEFT', group: 'Common' },
  { id: 'mlx', label: 'MLX', group: 'Common' },
  { id: 'onnx', label: 'ONNX', group: 'Common' },
]

export const HF_LICENSES_FALLBACK: VocabularyEntry[] = [
  'apache-2.0', 'mit', 'openrail', 'openrail++', 'creativeml-openrail-m', 'cc-by-4.0', 'cc-by-nc-4.0', 'gemma', 'llama3.1', 'other',
].map((id) => ({ id, label: id }))

/** Hub tags that mark a repo not safe for work. */
export const HF_NSFW_TAGS = ['not-for-all-audiences']

/** The Hub's libraries as browser entries: the featured ones first, then the rest it lists. */
export function hfLibraryEntries(libraries: readonly VocabularyEntry[]): VocabularyEntry[] {
  const featured = new Set(HF_FEATURED_LIBRARIES.map((entry) => entry.id))
  return [...HF_FEATURED_LIBRARIES, ...libraries.filter((entry) => !featured.has(entry.id)).map((entry) => ({ ...entry, group: 'More' }))]
}

/** ModelScope's `SortBy` keys (`PUT /api/v1/dolphin/models`). */
export const MODELSCOPE_SORTS: { id: ModelScopeSort; label: string }[] = [
  { id: 'Default', label: 'Default' },
  { id: 'DownloadsCount', label: 'Most downloaded' },
  { id: 'StarsCount', label: 'Most starred' },
  { id: 'GmtModified', label: 'Recently updated' },
]

export const MODELSCOPE_TASKS_FALLBACK: VocabularyEntry[] = [
  { id: 'text-to-image-synthesis', label: 'Text to Image' },
  { id: 'image-editing', label: 'Image Editing' },
  { id: 'image-to-image', label: 'Image to Image' },
  { id: 'text-to-video-synthesis', label: 'Text to Video' },
  { id: 'image-to-video', label: 'Image to Video' },
  { id: 'text-generation', label: 'Text Generation' },
  { id: 'text-to-speech', label: 'Text to Speech' },
]

export const MODELSCOPE_LIBRARIES_FALLBACK: VocabularyEntry[] = [
  { id: 'diffusers', label: 'Diffusers' },
  { id: 'transformers', label: 'Transformers' },
  { id: 'pytorch', label: 'PyTorch' },
  { id: 'safetensors', label: 'Safetensors' },
  { id: 'onnx', label: 'ONNX' },
]

export const MODELSCOPE_LICENSES_FALLBACK: VocabularyEntry[] = [
  { id: 'Apache License 2.0', label: 'Apache-2.0' },
  { id: 'MIT', label: 'MIT' },
  { id: '其他', label: 'Other' },
]

/** The vocabulary a source has when it can't be reached. */
export function fallbackVocabulary(source: SourceId): SourceVocabulary {
  if (source === 'civitai') return { source, types: CIVITAI_TYPES.map((entry) => entry.id), baseModels: CIVITAI_BASE_MODELS_FALLBACK }
  if (source === 'modelscope') {
    return { source, tasks: MODELSCOPE_TASKS_FALLBACK, libraries: MODELSCOPE_LIBRARIES_FALLBACK, licenses: MODELSCOPE_LICENSES_FALLBACK }
  }
  return { source, tasks: HF_TASKS_FALLBACK, libraries: HF_FEATURED_LIBRARIES, licenses: HF_LICENSES_FALLBACK }
}

// --- Queries over HTTP -------------------------------------------------------------------------

type FieldType = 'string' | 'list' | 'boolean' | 'number'
type QueryFields<Q> = { [K in Exclude<keyof Q, 'source'>]-?: FieldType }

/**
 * Every field of each source's query and how it travels in a URL (`GET /api/search?source=…`):
 * lists repeat their key. The client writes them with `toSearchParams`, the server reads them
 * with `searchQueryFromParams`; a new field is one line here plus its type.
 */
export const SEARCH_QUERY_FIELDS: {
  civitai: QueryFields<CivitaiSearchQuery>
  hf: QueryFields<HfSearchQuery>
  modelscope: QueryFields<ModelScopeSearchQuery>
} = {
  civitai: {
    q: 'string', types: 'list', baseModels: 'list', sort: 'string', period: 'string', checkpointType: 'string', username: 'string',
    tag: 'string', nsfw: 'boolean', rating: 'string', safeRating: 'string', hiddenWords: 'list', cursor: 'string', limit: 'number',
  },
  hf: {
    q: 'string', author: 'string', task: 'string', library: 'string', baseModel: 'string', relation: 'string', parameters: 'string',
    license: 'string', tags: 'list', sort: 'string', nsfw: 'boolean', rating: 'string', cursor: 'string', limit: 'number',
  },
  modelscope: {
    q: 'string', task: 'string', library: 'string', license: 'string', tags: 'list', sort: 'string',
    nsfw: 'boolean', rating: 'string', cursor: 'string', limit: 'number',
  },
}

/** The sources weightroom searches, as `source` parameters name them. */
export const SOURCE_IDS = Object.keys(SEARCH_QUERY_FIELDS) as SourceId[]

export class SearchQueryError extends Error {}

/**
 * API parameters read one way everywhere: lists repeat their key (`family=illustrious&family=noobai`), the rest appear
 * once; numbers must be at least 0, and what is refused is refused with `fail`'s error.
 */
export function readParams(params: URLSearchParams, fail: (message: string) => Error = (message) => new SearchQueryError(message)) {
  const one = (name: string) => params.get(name)?.trim() || undefined
  return {
    one,
    list: (name: string) => params.getAll(name).map((value) => value.trim()).filter(Boolean),
    number: (name: string) => {
      const raw = one(name)
      if (raw === undefined) return undefined
      const value = Number(raw)
      if (!Number.isFinite(value) || value < 0) throw fail(`${name} must be a number of at least 0.`)
      return value
    },
    /** a `source` parameter, refused when it names no source */
    source: (name = 'source') => {
      const raw = one(name)
      if (raw !== undefined && !(SOURCE_IDS as string[]).includes(raw)) throw fail(`Unknown source "${raw}".`)
      return raw as SourceId | undefined
    },
    /** `true` or `false`, refused otherwise */
    boolean: (name: string) => {
      const raw = one(name)
      if (raw === undefined) return undefined
      if (raw !== 'true' && raw !== 'false') throw fail(`${name} is true or false.`)
      return raw === 'true'
    },
    /** repeated `kind` parameters, refused when one names no kind */
    kinds: (name = 'kind') => {
      const ids = params.getAll(name).map((value) => value.trim()).filter(Boolean)
      for (const id of ids) if (!KINDS.some((entry) => entry.id === id)) throw fail(`Unknown kind "${id}".`)
      return ids as Kind[]
    },
  }
}

/** A search query from URL parameters (`source` picks the shape; unknown parameters are ignored). */
export function searchQueryFromParams(params: URLSearchParams): SearchQuery {
  const source = params.get('source') ?? 'civitai'
  if (!Object.hasOwn(SEARCH_QUERY_FIELDS, source)) throw new SearchQueryError(`Unknown source "${source}".`)
  const query: Record<string, unknown> = { source }
  for (const [name, type] of Object.entries(SEARCH_QUERY_FIELDS[source as SourceId])) {
    if (type === 'list') {
      const values = params.getAll(name).map((value) => value.trim()).filter(Boolean)
      if (values.length) query[name] = values
      continue
    }
    const raw = params.get(name)?.trim()
    if (!raw) continue
    if (type === 'boolean') query[name] = raw === 'true'
    else if (type === 'number') {
      const value = Number(raw)
      if (Number.isFinite(value) && value >= 0) query[name] = Math.floor(value)
    } else query[name] = raw
  }
  return query as SearchQuery
}

/** FNV-1a over the text: a short, stable name for it (not a secret, not collision-proof beyond what a page marker needs). */
function fnv1a(text: string): string {
  let hash = 0x811c9dc5
  for (let index = 0; index < text.length; index++) {
    hash ^= text.charCodeAt(index)
    hash = Math.imul(hash, 0x01000193) >>> 0
  }
  return hash.toString(36).padStart(7, '0')
}

/** Every field of the query but where it is in its results (`cursor`) and how many it shows at once (`limit`), in one stable order. */
export function searchSignature(query: SearchQuery): string {
  const fields = Object.entries(query).filter(([name, value]) => name !== 'cursor' && name !== 'limit' && value !== undefined).sort(([a], [b]) => a.localeCompare(b))
  return fnv1a(JSON.stringify(fields))
}

/**
 * Page markers (`SearchPage.next`) name the search they continue: `<signature>:<the source's own cursor>`. A marker
 * handed to another search (other words, filters, sort or source) is told apart, and that search starts at its first
 * page instead of sending the source a cursor it would refuse (Civitai: "Invalid cursor: expected 3 value(s) for this
 * sort, received 1").
 */
export function pageMarker(query: SearchQuery, cursor: string): string {
  return `${searchSignature(query)}:${cursor}`
}

/** The source's own cursor in a page marker of this search; null when the marker belongs to another search (or is none of ours). */
export function cursorOfMarker(query: SearchQuery, marker: string): string | null {
  const split = marker.indexOf(':')
  if (split <= 0) return null
  return marker.slice(0, split) === searchSignature(query) ? marker.slice(split + 1) || null : null
}

const CATALOG_SORTS: readonly NonNullable<CatalogQuery['sort']>[] = ['match', 'downloads', 'rating', 'likes', 'updated', 'seen']
const CATALOG_CONTENT: readonly NonNullable<CatalogQuery['content']>[] = ['any', 'sfw', 'nsfw']

/**
 * `GET /api/catalog` parameters as a `CatalogQuery`: lists repeat their key (`family=illustrious&family=noobai`), the
 * rest appear once. Unknown sources, kinds, sorts and content values are refused, not ignored.
 */
export function catalogQueryFromParams(params: URLSearchParams): CatalogQuery {
  const query: CatalogQuery = {}
  const { list, one, number, ...read } = readParams(params)
  const source = read.source()
  if (source !== undefined) query.source = source
  const family = list('family')
  if (family.length) query.family = family
  const lineage = read.boolean('lineage')
  if (lineage !== undefined) query.lineage = lineage
  const kind = read.kinds()
  if (kind.length) query.kind = kind
  const tags = list('tags')
  if (tags.length) query.tags = tags
  const q = one('q')
  if (q !== undefined) query.q = q
  const content = one('content')
  if (content !== undefined) {
    if (!(CATALOG_CONTENT as readonly string[]).includes(content)) throw new SearchQueryError(`content is ${CATALOG_CONTENT.join(', ')}.`)
    query.content = content as CatalogQuery['content']
  }
  const sort = one('sort')
  if (sort !== undefined) {
    if (!(CATALOG_SORTS as readonly string[]).includes(sort)) throw new SearchQueryError(`sort is ${CATALOG_SORTS.join(', ')}.`)
    query.sort = sort as CatalogQuery['sort']
  }
  const seen = number('seenWithinHours')
  if (seen !== undefined) query.seenWithinHours = seen
  const limit = number('limit')
  if (limit !== undefined) query.limit = Math.floor(limit)
  const offset = number('offset')
  if (offset !== undefined) query.offset = Math.floor(offset)
  return query
}

/**
 * A query for one source from weightroom's own terms (the CLI's `--kind`/`--family`): Civitai
 * gets the types and base models (the whole lineage) they stand for, the Hub the family's tags.
 */
export function searchQueryFor(
  source: SourceId, terms: { q?: string; kind?: Kind; family?: string; nsfw?: boolean; limit?: number },
): SearchQuery {
  const { q, kind, family, nsfw, limit } = terms
  if (source === 'civitai') {
    const types = kind ? civitaiTypesForKind(kind) : []
    const baseModels = family ? civitaiBaseModelsForFamily(family, { lineage: true }) : []
    return { source, q, nsfw, limit, ...(types.length ? { types } : {}), ...(baseModels.length ? { baseModels } : {}) }
  }
  const tags = family ? getFamily(family)?.aliases.hfTags ?? [] : []
  return { source, q, nsfw, limit, ...(tags.length ? { tags } : {}) }
}
