import type { DigestOptions } from './digest.ts'
import { readParams, SOURCE_IDS } from './search.ts'
import type { DigestParams, NotesQuery, ResearchNoteInput, ResearchRequest, ResearchVerdict, SourceId } from './types.ts'

/**
 * What research input weightroom takes (pure): the verdicts a note can give, how long its parts may be, a note or a
 * digest request checked before the server acts on it, and `GET /api/research/notes` / digest parameters. Anything out
 * of bounds is refused with a reason, never cut or clamped. The notes are kept by the server (`server/src/research.ts`).
 */

export const RESEARCH_VERDICTS: readonly ResearchVerdict[] = ['recommended', 'promising', 'rejected']

/** The longest each part of a note may be (characters), and the largest LoRA strength either way. */
export const NOTE_LIMITS = { modelId: 200, versionId: 200, author: 80, topic: 200, text: 4000, prompting: 2000, strength: 5 } as const

/** A digest's example themes and description characters when the caller does not say. */
export const DIGEST_DEFAULTS: DigestOptions = { terms: 24, descriptionChars: 900 }

/** The most a digest may ask for: themes, description characters, excluded terms (and their length), and models at once. */
export const DIGEST_LIMITS = { terms: 100, descriptionChars: 20_000, exclude: 200, excludeChars: 80, models: 50 } as const

/** Notes a page holds when the caller does not say, and at most. */
export const NOTES_PAGE = { limit: 50, max: 200 } as const

export class ResearchInputError extends Error {}

const isRecord = (value: unknown): value is Record<string, unknown> => Boolean(value) && typeof value === 'object' && !Array.isArray(value)

function text(value: unknown, field: string, max: number, required: true): string
function text(value: unknown, field: string, max: number, required: false): string | null
function text(value: unknown, field: string, max: number, required: boolean): string | null {
  if (value === undefined || value === null || (typeof value === 'string' && !value.trim())) {
    if (required) throw new ResearchInputError(`${field} is required.`)
    return null
  }
  if (typeof value !== 'string') throw new ResearchInputError(`${field} must be text.`)
  const trimmed = value.trim()
  if (trimmed.length > max) throw new ResearchInputError(`${field} is at most ${max} characters.`)
  return trimmed
}

function sourceOf(value: unknown, field = 'source'): SourceId {
  if (typeof value !== 'string' || !(SOURCE_IDS as string[]).includes(value)) throw new ResearchInputError(`${field} is ${SOURCE_IDS.join(' or ')}.`)
  return value as SourceId
}

/** A note as the server keeps it: every part checked and trimmed, optional parts null when left out. */
export function checkedNote(input: unknown): ResearchNoteInput {
  if (!isRecord(input)) throw new ResearchInputError('A note is a JSON object.')
  const verdict = input.verdict
  if (typeof verdict !== 'string' || !(RESEARCH_VERDICTS as readonly string[]).includes(verdict)) {
    throw new ResearchInputError(`verdict is ${RESEARCH_VERDICTS.join(', ')}.`)
  }
  const strength = input.strength ?? null
  if (strength !== null && (typeof strength !== 'number' || !Number.isFinite(strength) || Math.abs(strength) > NOTE_LIMITS.strength)) {
    throw new ResearchInputError(`strength is a number from -${NOTE_LIMITS.strength} to ${NOTE_LIMITS.strength}.`)
  }
  return {
    source: sourceOf(input.source),
    modelId: text(input.modelId, 'modelId', NOTE_LIMITS.modelId, true),
    versionId: text(input.versionId, 'versionId', NOTE_LIMITS.versionId, false),
    author: text(input.author, 'author', NOTE_LIMITS.author, true),
    topic: text(input.topic, 'topic', NOTE_LIMITS.topic, true),
    verdict: verdict as ResearchVerdict,
    text: text(input.text, 'text', NOTE_LIMITS.text, true),
    prompting: text(input.prompting, 'prompting', NOTE_LIMITS.prompting, false),
    strength,
  }
}

/** Digest options from what was asked, the defaults filled in. */
export function digestOptionsOf(params: DigestParams): DigestOptions {
  const whole = (value: unknown, field: string, max: number, fallback: number) => {
    if (value === undefined || value === null) return fallback
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0 || value > max) throw new ResearchInputError(`${field} is a whole number from 0 to ${max}.`)
    return value
  }
  const exclude = params.exclude ?? []
  if (!Array.isArray(exclude) || exclude.length > DIGEST_LIMITS.exclude) throw new ResearchInputError(`exclude is a list of at most ${DIGEST_LIMITS.exclude} terms.`)
  for (const term of exclude) {
    if (typeof term !== 'string' || term.length > DIGEST_LIMITS.excludeChars) throw new ResearchInputError(`each excluded term is text of at most ${DIGEST_LIMITS.excludeChars} characters.`)
  }
  return {
    terms: whole(params.terms, 'terms', DIGEST_LIMITS.terms, DIGEST_DEFAULTS.terms),
    descriptionChars: whole(params.descriptionChars, 'descriptionChars', DIGEST_LIMITS.descriptionChars, DIGEST_DEFAULTS.descriptionChars),
    ...(exclude.length ? { exclude: exclude.map((term) => term.trim()).filter(Boolean) } : {}),
  }
}

/** `POST /api/research/digests`' body checked: 1 to `DIGEST_LIMITS.models` models, each a source and an id. */
export function checkedResearchRequest(body: unknown): ResearchRequest {
  if (!isRecord(body)) throw new ResearchInputError('The request is a JSON object.')
  const models = body.models
  if (!Array.isArray(models) || models.length < 1 || models.length > DIGEST_LIMITS.models) {
    throw new ResearchInputError(`models is a list of 1 to ${DIGEST_LIMITS.models} models.`)
  }
  if (body.refresh !== undefined && typeof body.refresh !== 'boolean') throw new ResearchInputError('refresh is true or false.')
  const params: DigestParams = {
    ...(body.terms !== undefined ? { terms: body.terms as number } : {}),
    ...(body.descriptionChars !== undefined ? { descriptionChars: body.descriptionChars as number } : {}),
    ...(body.exclude !== undefined ? { exclude: body.exclude as string[] } : {}),
  }
  digestOptionsOf(params)
  return {
    ...params,
    models: models.map((model, index) => {
      if (!isRecord(model)) throw new ResearchInputError(`models[${index}] is { source, id }.`)
      return { source: sourceOf(model.source, `models[${index}].source`), id: text(model.id, `models[${index}].id`, NOTE_LIMITS.modelId, true) }
    }),
    ...(body.refresh !== undefined ? { refresh: body.refresh } : {}),
  }
}

const fail = (message: string) => new ResearchInputError(message)

/** A digest's parameters from a URL (`terms`, `descriptionChars`, repeated `exclude`); `digestOptionsOf` checks their bounds. */
export function digestParamsFromParams(params: URLSearchParams): DigestParams {
  const { list, number } = readParams(params, fail)
  const terms = number('terms')
  const descriptionChars = number('descriptionChars')
  const exclude = list('exclude')
  return {
    ...(terms !== undefined ? { terms } : {}),
    ...(descriptionChars !== undefined ? { descriptionChars } : {}),
    ...(exclude.length ? { exclude } : {}),
  }
}

/** `GET /api/research/notes` parameters as a `NotesQuery`; lists (`verdict`, `family`, `kind`) repeat their key. */
export function notesQueryFromParams(params: URLSearchParams): NotesQuery {
  const { list, one, number, ...read } = readParams(params, fail)
  const query: NotesQuery = {}
  const q = one('q')
  if (q !== undefined) query.q = q
  const source = read.source()
  if (source !== undefined) query.source = source
  const model = one('model')
  if (model !== undefined) query.model = model
  const verdict = list('verdict')
  for (const value of verdict) if (!(RESEARCH_VERDICTS as readonly string[]).includes(value)) throw fail(`verdict is ${RESEARCH_VERDICTS.join(', ')}.`)
  if (verdict.length) query.verdict = verdict as ResearchVerdict[]
  const author = one('author')
  if (author !== undefined) query.author = author
  const family = list('family')
  if (family.length) query.family = family
  const lineage = read.boolean('lineage')
  if (lineage !== undefined) query.lineage = lineage
  const kind = read.kinds()
  if (kind.length) query.kind = kind
  const limit = number('limit')
  if (limit !== undefined) {
    if (limit < 1 || limit > NOTES_PAGE.max) throw fail(`limit is from 1 to ${NOTES_PAGE.max}.`)
    query.limit = Math.floor(limit)
  }
  const offset = number('offset')
  if (offset !== undefined) query.offset = Math.floor(offset)
  return query
}
