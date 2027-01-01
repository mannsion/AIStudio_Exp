import { createHttp, HttpError, rangedByteSource } from '../../http/mod.ts'
import type { Http } from '../../http/mod.ts'
import { CIVITAI_SAFE_RATINGS, CIVITAI_SITES, contentRatingOf, DEFAULT_CIVITAI_SAFE_RATING, fallbackVocabulary, fitsRating } from '../../core/mod.ts'
import type {
  ByteSource, Reference, RemoteFile, Resolution, SearchPage, CivitaiSearchQuery, SearchQuery, SourcePage, SourceVocabulary, VocabularySource,
} from '../../core/mod.ts'
import { buildCivitaiSearchParams, civitaiSearchWords, missingWords } from './query.ts'
import { toGalleryImage, toModelDetail, toResolution, toSearchHit } from './mapping.ts'
import type { CivitaiEnums, CivitaiImagesPage, CivitaiModel, CivitaiModelsPage, CivitaiModelVersionDetail } from './wire.ts'

export type CivitaiSourceOptions = {
  apiKey?: string
  /** the REST API; civitai.com and civitai.red serve the same one (default civitai.com) */
  baseUrl?: string
  http?: Http
  /** the API host's gate: requests in flight at once (default 4) and the least time between two starts (default 150 ms) */
  gate?: { maxConcurrent?: number; minIntervalMs?: number }
}

/** Civitai's API is shared by everyone: at most this many requests in flight, started at least this far apart. */
export const CIVITAI_GATE = { maxConcurrent: 4, minIntervalMs: 150 }

const DEFAULT_BASE_URL = 'https://civitai.com/api/v1'
/** Civitai's largest page of models. */
const CIVITAI_PAGE_MAX = 100
/** How many pages one word search reads at most while filling a page of hits. */
const WORD_SEARCH_PAGES = 10

function originOf(url: string): string {
  return new URL(url).origin
}

/** `WEIGHTROOM_CIVITAI_API` → the REST API base: empty means civitai.com; otherwise a URL on civitai.com or civitai.red (the key is never sent anywhere else). */
/**
 * With NSFW off, only models whose Civitai rating (`nsfwLevel` bits) stays within the safe rating:
 * Civitai's `nsfw=false` only drops models whose creator flagged them. With NSFW on, the models that fit the
 * rating chosen (`fitsRating`: all, adult only, or one rating exactly).
 */
export function withinRating(query: CivitaiSearchQuery) {
  const mask = query.nsfw ? null : CIVITAI_SAFE_RATINGS.find((rating) => rating.id === (query.safeRating ?? DEFAULT_CIVITAI_SAFE_RATING))?.mask ?? null
  const rating = query.nsfw ? contentRatingOf(query.rating) : 'all'
  const words = query.nsfw ? [] : (query.hiddenWords ?? []).map((word) => word.trim().toLowerCase()).filter(Boolean)
  return (model: { nsfwLevel?: number; nsfw?: boolean; name?: string; tags?: string[] }) => {
    if (mask !== null && ((model.nsfwLevel ?? 0) & ~mask) !== 0) return false
    if (!fitsRating(rating, model.nsfwLevel ?? 0, model.nsfw === true)) return false
    const text = `${model.name ?? ''} ${(model.tags ?? []).join(' ')}`.toLowerCase()
    return !words.some((word) => text.includes(word))
  }
}

export function civitaiApiUrl(setting: string | undefined): string | undefined {
  const value = setting?.trim()
  if (!value) return undefined
  let origin: string
  try {
    origin = new URL(value.includes('//') ? value : `https://${value}`).origin
  } catch {
    origin = ''
  }
  if (!(Object.values(CIVITAI_SITES) as string[]).includes(origin)) {
    throw new Error(`WEIGHTROOM_CIVITAI_API must be on ${Object.values(CIVITAI_SITES).join(' or ')}, got "${value}"`)
  }
  return `${origin}/api/v1`
}

export function createCivitaiSource(options: CivitaiSourceOptions = {}): VocabularySource {
  const baseUrl = (options.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, '')
  const apiOrigin = originOf(baseUrl)
  const http = options.http ?? createHttp({
    userAgent: 'weightroom/0.1 (+civitai source)',
    hosts: { [new URL(apiOrigin).host]: { ...CIVITAI_GATE, ...options.gate } },
    // the key belongs to Civitai, not to a front end: download URLs carry whichever host answered the API
    auth: options.apiKey
      ? [...new Set([apiOrigin, ...Object.values(CIVITAI_SITES)])].map((origin) => ({ origin, header: 'Authorization', value: `Bearer ${options.apiKey}` }))
      : [],
  })

  async function getModel(modelId: number, signal?: AbortSignal): Promise<CivitaiModel> {
    return await http.json<CivitaiModel>(`${baseUrl}/models/${modelId}`, { signal })
  }

  async function getVersion(versionId: number, signal?: AbortSignal): Promise<CivitaiModelVersionDetail> {
    return await http.json<CivitaiModelVersionDetail>(`${baseUrl}/model-versions/${versionId}`, { signal })
  }

  async function getVersionByHash(sha256: string, signal?: AbortSignal): Promise<CivitaiModelVersionDetail> {
    return await http.json<CivitaiModelVersionDetail>(`${baseUrl}/model-versions/by-hash/${sha256}`, { signal })
  }

  async function resolveVersionAndModel(
    versionId: number, expectedModelId: number | undefined, signal: AbortSignal | undefined,
  ): Promise<{ version: CivitaiModelVersionDetail; model: CivitaiModel }> {
    const version = await getVersion(versionId, signal)
    if (expectedModelId != null && version.modelId !== expectedModelId) {
      throw new Error(`Civitai version ${versionId} does not belong to model ${expectedModelId}`)
    }
    const model = await getModel(version.modelId, signal)
    return { version, model }
  }

  /** The version/model pair a reference names, resolving a model-only reference to its latest version — shared by resolve() and page(). */
  async function versionAndModelFor(ref: Reference, signal: AbortSignal | undefined): Promise<{ version: CivitaiModelVersionDetail; model: CivitaiModel }> {
    if (ref.source === 'civitai-hash') {
      const version = await getVersionByHash(ref.sha256, signal)
      const model = await getModel(version.modelId, signal)
      return { version, model }
    }
    if (ref.source !== 'civitai') throw new Error(`civitai source cannot resolve a '${ref.source}' reference`)
    if (ref.versionId != null) return await resolveVersionAndModel(ref.versionId, ref.modelId, signal)
    if (ref.modelId != null) {
      const model = await getModel(ref.modelId, signal)
      const latest = model.modelVersions[0]
      if (!latest) throw new Error(`Civitai model ${ref.modelId} has no versions`)
      const version = await getVersion(latest.id, signal)
      return { version, model }
    }
    throw new Error('civitai reference needs a modelId, versionId, or sha256')
  }

  /** Civitai's largest page of images per read. */
  const IMAGES_PAGE_MAX = 200

  /** A version's gallery, popularity first, paged until Civitai has no more or `limit` is reached. */
  async function fetchGallery(versionId: number, limit: number, signal?: AbortSignal) {
    const images: CivitaiImagesPage['items'] = []
    let cursor: string | undefined
    while (images.length < limit) {
      const params = new URLSearchParams({ modelVersionId: String(versionId), sort: 'Most Reactions', withMeta: 'true', limit: String(Math.min(IMAGES_PAGE_MAX, limit - images.length)) })
      if (cursor) params.set('cursor', cursor)
      const page = await http.json<CivitaiImagesPage>(`${baseUrl}/images?${params}`, { signal })
      images.push(...page.items)
      cursor = page.metadata?.nextCursor ?? undefined
      if (!cursor || page.items.length === 0) break
    }
    return images.slice(0, limit)
  }

  const source: VocabularySource = {
    id: 'civitai',

    async search(query: SearchQuery, signal?: AbortSignal): Promise<SearchPage> {
      if (query.source !== 'civitai') throw new Error(`civitai source cannot run a '${query.source}' search`)
      const keep = withinRating(query)
      // Civitai matches the words first and filters each page of matches afterwards by type and base model, so a word
      // search narrowed by them finds next to nothing ("anime" found no Qwen 2.1 model and one Illustrious LoRA of
      // thousands, checked live 2026-10-11). Such a search reads the narrowed models themselves, without the words, and
      // keeps those that mention every word (`missingWords`: name, tags, creator, versions, trigger words, description).
      // A word search reads on in Civitai's largest pages until it has a page of hits, or has read WORD_SEARCH_PAGES of
      // them; `next` continues from where it stopped. When fewer than a page mention every word, the models read that
      // mention at least half of them follow, most first, each with the words it lacks (`missing`), as Civitai's own
      // search drops words.
      const words = query.q?.trim() ? civitaiSearchWords(query) : []
      const local = Boolean(query.q?.trim() && (query.types?.length || query.baseModels?.length))
      const asked = local ? { ...query, q: undefined } : query
      // a narrowing rating (adult only, one rating) keeps few of each page, so it reads on like a word search
      const narrowed = query.nsfw === true && contentRatingOf(query.rating) !== 'all'
      const reads = query.q?.trim() || narrowed ? WORD_SEARCH_PAGES : 1
      const wanted = query.limit ?? 24
      const hits: SearchPage['hits'] = []
      const partial: SearchPage['hits'] = []
      let cursor = query.cursor
      let next: string | null = null
      let total: number | undefined
      for (let read = 0; read < reads; read++) {
        // the first read asks for the page the caller wants; reading on (and matching words here) asks for as many as Civitai gives at once
        const params = buildCivitaiSearchParams({ ...asked, ...(local || narrowed || read > 0 ? { limit: CIVITAI_PAGE_MAX } : {}), ...(cursor ? { cursor } : {}) })
        const page = await http.json<CivitaiModelsPage>(`${baseUrl}/models?${params}`, { signal }, { ttlMs: 60_000 })
        for (const model of page.items.filter(keep)) {
          const missing = local ? missingWords(model, words) : []
          if (!missing.length) hits.push(toSearchHit(model))
          else if (words.length - missing.length >= Math.ceil(words.length / 2)) partial.push({ ...toSearchHit(model), missing })
        }
        next = page.metadata?.nextCursor != null ? String(page.metadata.nextCursor) : null
        // Civitai's total counts what it matched; matched here, the total of the narrowed models would mislead
        if (!local) total ??= page.metadata?.totalItems
        if (hits.length >= wanted || !next) break
        cursor = next
      }
      // the fewest words missing first, in Civitai's order among equals (the sort is stable)
      if (hits.length < wanted) hits.push(...partial.sort((a, b) => a.missing!.length - b.missing!.length).slice(0, wanted - hits.length))
      return { hits, next, total }
    },

    async detail(id: string, signal?: AbortSignal) {
      const model = await getModel(Number(id), signal)
      return toModelDetail(model)
    },

    /** Civitai's own model types and base models (`GET /enums`, kept a day); the core lists when it can't be read. */
    async vocabulary(signal?: AbortSignal): Promise<SourceVocabulary> {
      try {
        const enums = await http.json<CivitaiEnums>(`${baseUrl}/enums`, { signal }, { ttlMs: 24 * 60 * 60_000 })
        const fallback = fallbackVocabulary('civitai') as Extract<SourceVocabulary, { source: 'civitai' }>
        return {
          source: 'civitai',
          types: enums.ModelType?.length ? enums.ModelType : fallback.types,
          baseModels: enums.BaseModel?.length ? enums.BaseModel : fallback.baseModels,
        }
      } catch (error) {
        if (signal?.aborted) throw error
        return fallbackVocabulary('civitai')
      }
    },

    async resolve(ref: Reference, signal?: AbortSignal): Promise<Resolution> {
      const { version, model } = await versionAndModelFor(ref, signal)
      const fileId = ref.source === 'civitai' ? ref.fileId : undefined
      return toResolution(version, model, fileId)
    },

    /** The whole page: the model's own API JSON (every version) with the resolved version's own detail JSON beside it, and that version's gallery with generation meta, up to `options.galleryLimit`. Civitai has no README, so `readme` stays unset. */
    async page(ref: Reference, options: { signal?: AbortSignal; galleryLimit: number }): Promise<SourcePage> {
      const { version, model } = await versionAndModelFor(ref, options.signal)
      const gallery = await fetchGallery(version.id, Math.max(0, options.galleryLimit), options.signal)
      return {
        schema: 1,
        source: 'civitai',
        fetchedAt: new Date().toISOString(),
        url: `${apiOrigin}/models/${model.id}?modelVersionId=${version.id}`,
        raw: { model, version },
        gallery: gallery.map(toGalleryImage),
      }
    },

    bytes(file: RemoteFile): ByteSource {
      const inner = rangedByteSource(http, {
        name: file.name,
        size: file.size,
        sha256: file.sha256,
        url: () => file.url,
      })
      // Civitai's storage throttles (HTTP 429) a file fetched in many ranges at once, and one fetched in many requests:
      // two ranges at a time per file, each large, so a 20 GB checkpoint is about 40 requests and not 1,250
      return { ...wrapEarlyAccess(inner, apiOrigin), maxConcurrentRanges: CIVITAI_RANGES, rangeSize: CIVITAI_RANGE_SIZE }
    },

    pageTexts: civitaiPageTexts,
    pageBaseModels: civitaiPageBaseModels,
  }

  return source
}

/** The installed version's own notes, then the model description — in `civitaiFullCard`'s order, just not merged into one card (`core/src/sizes.ts`'s "card" step). */
export function civitaiPageTexts(page: SourcePage): { label: string; url?: string; text: string }[] {
  const { model, version } = page.raw as { model: CivitaiModel; version: CivitaiModelVersionDetail }
  const texts: { label: string; url?: string; text: string }[] = []
  if (version.description) texts.push({ label: 'Civitai version notes', url: page.url, text: version.description })
  if (model.description) texts.push({ label: 'Civitai description', url: page.url, text: model.description })
  return texts
}

/** The installed version's own `baseModel` string. */
export function civitaiPageBaseModels(page: SourcePage): string[] {
  const { version } = page.raw as { model: CivitaiModel; version: CivitaiModelVersionDetail }
  return version.baseModel ? [version.baseModel] : []
}

/** Ranges of one Civitai file fetched at once (its storage answers 429 to more). */
const CIVITAI_RANGES = 2

/**
 * Bytes in one range of a Civitai file. Its storage hosts (b2.civitai.com, b2-large.civitai.com) answer 429 with a 60 s
 * Retry-After to a client that sends many requests: at the transfer's default 16 MB a large checkpoint was over a
 * thousand requests and spent most of its time waiting (175 refusals on one file in a day, 2026-11-16). 512 MB keeps a
 * resumed download from losing more than that much of one range.
 */
export const CIVITAI_RANGE_SIZE = 512 * 1024 * 1024

/**
 * Civitai answers a gated (Early Access) or key-less download with a 403/401 straight from its own
 * API origin (no redirect to storage happened at all) — turned into a clear, specific message
 * instead of a bare HttpError, same idea as the vendor C# client's `IsEarlyAccessAsync` check.
 */
function wrapEarlyAccess(source: ByteSource, apiOrigin: string): ByteSource {
  return {
    ...source,
    async get(range, signal, onWait) {
      try {
        return await source.get(range, signal, onWait)
      } catch (error) {
        if (error instanceof HttpError && (error.status === 401 || error.status === 403) && error.url.startsWith(apiOrigin)) {
          throw new Error(
            `Civitai download endpoint returned HTTP ${error.status}. This file may be gated by Civitai Early Access, ` +
              'or needs an API key with access to this model version.',
          )
        }
        throw error
      }
    },
  }
}
