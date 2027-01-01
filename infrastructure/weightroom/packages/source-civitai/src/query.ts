import { CIVITAI_CHECKPOINT_TYPES, CIVITAI_PERIODS, CIVITAI_SORTS } from '../../core/mod.ts'
import type { CivitaiSearchQuery } from '../../core/mod.ts'
import type { CivitaiModel } from './wire.ts'

const SORTS = new Set<string>(CIVITAI_SORTS.map((sort) => sort.id))
const PERIODS = new Set<string>(CIVITAI_PERIODS.map((period) => period.id))
const CHECKPOINT_TYPES = new Set<string>(CIVITAI_CHECKPOINT_TYPES.map((type) => type.id))

/**
 * Civitai's `GET /models` parameters for a `CivitaiSearchQuery` — the query is already in Civitai's
 * vocabulary, so this only drops what Civitai would refuse (an unknown sort, period or checkpoint
 * type is a 400 there). Types and base models pass through: Civitai adds new ones all the time.
 * Cursor pagination only — Civitai rejects `page` alongside `query`, so `page` is never sent. NSFW
 * is off unless asked for.
 */
export function buildCivitaiSearchParams(query: CivitaiSearchQuery): URLSearchParams {
  const params = new URLSearchParams()
  if (query.q?.trim()) params.set('query', query.q.trim())
  for (const type of new Set(query.types ?? [])) params.append('types', type)
  for (const baseModel of new Set(query.baseModels ?? [])) params.append('baseModels', baseModel)
  if (query.sort && SORTS.has(query.sort)) params.set('sort', query.sort)
  if (query.period && PERIODS.has(query.period)) params.set('period', query.period)
  if (query.checkpointType && CHECKPOINT_TYPES.has(query.checkpointType)) params.set('checkpointType', query.checkpointType)
  if (query.username?.trim()) params.set('username', query.username.trim())
  if (query.tag?.trim()) params.set('tag', query.tag.trim())
  params.set('nsfw', String(query.nsfw === true))
  if (query.limit != null) params.set('limit', String(query.limit))
  if (query.cursor) params.set('cursor', query.cursor)
  return params
}

/** Words that only say what a narrowed search's filters already pick: model types and the kind of file. */
const FILTER_WORDS = new Set(['lora', 'loras', 'locon', 'dora', 'lycoris', 'checkpoint', 'checkpoints', 'model', 'models', 'unet'])

/** Lowercased words of a text; a dot stays inside a word ("2.1", "flux.1"), single letters only when they are digits. */
function wordsOf(text: string): string[] {
  return text.toLowerCase().split(/[^\p{L}\p{N}.]+/u).map((word) => word.replace(/^\.+|\.+$/g, '')).filter((word) => word.length > 1 || /\d/.test(word))
}

/**
 * The words a narrowed search (types or base models chosen) matches itself (`missingWords`): the query's words without
 * the ones that only repeat its filters ("qwen" and "2.1" when the base model is Qwen 2.1, "lora" for LoRAs).
 */
export function civitaiSearchWords(query: CivitaiSearchQuery): string[] {
  const named = [...(query.baseModels ?? []), ...(query.types ?? [])].flatMap(wordsOf)
  const filters = new Set([...FILTER_WORDS, ...named, ...named.flatMap((word) => word.split('.'))])
  return [...new Set(wordsOf(query.q ?? ''))].filter((word) => !filters.has(word))
}

/**
 * Whether the text mentions a word: where one of its words starts with it ("ink" in "inkling", never in "pink"); a word
 * of a script written without spaces anywhere in it.
 */
function mentions(text: string, word: string): boolean {
  if (!/^[a-z0-9.]+$/.test(word)) return text.includes(word)
  return new RegExp(`(?<![\\p{L}\\p{N}])${word.replaceAll('.', '\\.')}`, 'u').test(text)
}

/** The words a listed model does not mention: in its name, tags, creator, versions' names and trigger words, or its description. */
export function missingWords(model: CivitaiModel, words: readonly string[]): string[] {
  if (!words.length) return []
  const text = [
    model.name, ...(model.tags ?? []), model.creator?.username ?? '',
    ...model.modelVersions.flatMap((version) => [version.name, ...(version.trainedWords ?? [])]),
    (model.description ?? '').replace(/<[^>]*>/g, ' ').replace(/&[a-z0-9#]+;/gi, ' '),
  ].join(' ').toLowerCase()
  return words.filter((word) => !mentions(text, word))
}
