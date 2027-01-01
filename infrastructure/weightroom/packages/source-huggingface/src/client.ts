import { createHttp, HttpError, rangedByteSource, snippet } from '../../http/mod.ts'
import type { Http } from '../../http/mod.ts'
import { contentRatingOf, fallbackVocabulary, HF_TASK_GROUPS } from '../../core/mod.ts'
import type { ByteSource, Reference, RemoteFile, Resolution, SearchPage, SearchQuery, SourcePage, SourceVocabulary, VocabularySource } from '../../core/mod.ts'
import { parseHfCard } from './card.ts'
import { toModelDetail, toResolution, toSearchHit } from './mapping.ts'
import { parseNextLink } from './pagination.ts'
import { buildHfSearchParams, HF_SEARCH_EXPAND, hfCursorFromLink } from './query.ts'
import type { HfModel, HfTagsByType, HfTreeEntry } from './wire.ts'

export type HuggingFaceSourceOptions = {
  token?: string
  baseUrl?: string
  http?: Http
  /** the Hub API host's gate: requests in flight at once (default 4) and the least time between two starts (default 0) */
  gate?: { maxConcurrent?: number; minIntervalMs?: number }
}

/** The Hub's API: at most this many requests in flight, no spacing (it answers 429 with Retry-After, which pauses the host). */
export const HF_GATE = { maxConcurrent: 4, minIntervalMs: 0 }

const DEFAULT_BASE_URL = 'https://huggingface.co'

export function createHuggingFaceSource(options: HuggingFaceSourceOptions = {}): VocabularySource {
  const origin = (options.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, '')
  const apiOrigin = new URL(origin).origin
  const http = options.http ?? createHttp({
    userAgent: 'weightroom/0.1 (+huggingface source)',
    hosts: { [new URL(apiOrigin).host]: { ...HF_GATE, ...options.gate } },
    auth: options.token ? [{ origin: apiOrigin, header: 'Authorization', value: `Bearer ${options.token}` }] : [],
  })

  async function requestJson<T>(url: string, signal?: AbortSignal): Promise<{ body: T; headers: Headers }> {
    const response = await http.request(url, { signal, retry: true })
    if (!response.ok) throw new HttpError(response.status, response.url || url, await snippet(response))
    return { body: (await response.json()) as T, headers: response.headers }
  }

  /** One repo with everything the detail and a resolution read: file sizes and LFS hashes (`blobs`), the card data, the Hub's facts. */
  async function getModel(repo: string, signal?: AbortSignal): Promise<HfModel> {
    const expand = HF_SEARCH_EXPAND.map((field) => `expand[]=${field}`).join('&')
    return await http.json<HfModel>(`${origin}/api/models/${repo}?blobs=true&${expand}`, { signal }, { ttlMs: 60_000 })
  }

  async function resolveCommit(repo: string, revision: string | undefined, signal?: AbortSignal): Promise<string> {
    const rev = revision ?? 'main'
    const data = await http.json<{ sha: string }>(
      `${origin}/api/models/${repo}/revision/${encodeURIComponent(rev)}`,
      { signal },
      { ttlMs: 300_000 },
    )
    return data.sha
  }

  async function fetchTree(repo: string, commit: string, signal?: AbortSignal): Promise<HfTreeEntry[]> {
    let url: string | null = `${origin}/api/models/${repo}/tree/${commit}?recursive=true&expand=true`
    const all: HfTreeEntry[] = []
    while (url) {
      const { body, headers } = await requestJson<HfTreeEntry[]>(url, signal)
      all.push(...body)
      url = parseNextLink(headers.get('link'))
    }
    return all.filter((entry) => entry.type === 'file')
  }

  /** Card fetch failures never fail the caller (design.md §7) — `null` means "no README", not an error. */
  async function fetchReadme(repo: string, commit: string, signal?: AbortSignal): Promise<string | null> {
    const response = await http.request(`${origin}/${repo}/resolve/${commit}/README.md`, { signal, retry: true })
    if (response.status === 404) {
      await response.body?.cancel().catch(() => {})
      return null
    }
    if (!response.ok) throw new HttpError(response.status, response.url || repo, await snippet(response))
    return await response.text()
  }

  const source: VocabularySource = {
    id: 'hf',

    /**
     * The page is rebuilt from the query each time; the cursor is only the Hub's opaque `cursor` value. Repos the Hub marks
     * not-for-all-audiences are left out unless `nsfw`; with `nsfw` and an adult rating, only they are kept (the Hub has no levels).
     */
    async search(query: SearchQuery, signal?: AbortSignal): Promise<SearchPage> {
      if (query.source !== 'hf') throw new Error(`huggingface source cannot run a '${query.source}' search`)
      const { body, headers } = await requestJson<HfModel[]>(`${origin}/api/models?${buildHfSearchParams(query)}`, signal)
      const adultOnly = query.nsfw === true && contentRatingOf(query.rating) !== 'all'
      const hits = body.map((model) => toSearchHit(model, origin)).filter((hit) => query.nsfw === true ? !adultOnly || hit.nsfw : !hit.nsfw)
      return { hits, next: hfCursorFromLink(headers.get('link')) }
    },

    /** The Hub's own task, library and license lists (`GET /api/models-tags-by-type`, kept a day); the core lists when it can't be read. */
    async vocabulary(signal?: AbortSignal): Promise<SourceVocabulary> {
      try {
        const tags = await http.json<HfTagsByType>(`${origin}/api/models-tags-by-type`, { signal }, { ttlMs: 24 * 60 * 60_000 })
        const fallback = fallbackVocabulary('hf') as Extract<SourceVocabulary, { source: 'hf' }>
        const groups = new Set(HF_TASK_GROUPS.map((group) => group.id))
        const tasks = (tags.pipeline_tag ?? []).map((tag) => ({ id: tag.id, label: tag.label, group: tag.subType && groups.has(tag.subType) ? tag.subType : 'other' }))
        const libraries = (tags.library ?? []).map((tag) => ({ id: tag.id, label: tag.label }))
        const licenses = (tags.license ?? []).map((tag) => ({ id: tag.id.replace(/^license:/, ''), label: tag.label }))
        return {
          source: 'hf',
          tasks: tasks.length ? tasks : fallback.tasks,
          libraries: libraries.length ? libraries : fallback.libraries,
          licenses: licenses.length ? licenses : fallback.licenses,
        }
      } catch (error) {
        if (signal?.aborted) throw error
        return fallbackVocabulary('hf')
      }
    },

    async detail(id: string, signal?: AbortSignal) {
      const model = await getModel(id, signal)
      const commit = model.sha ?? 'main'
      let card: string | undefined
      try {
        card = (await fetchReadme(id, commit, signal)) ?? undefined
      } catch {
        card = undefined // never fail detail() over a card fetch problem
      }
      return toModelDetail(model, card, origin)
    },

    async resolve(ref: Reference, signal?: AbortSignal): Promise<Resolution> {
      if (ref.source !== 'hf') throw new Error(`huggingface source cannot resolve a '${ref.source}' reference`)
      const commit = await resolveCommit(ref.repo, ref.revision, signal)
      const [model, tree] = await Promise.all([getModel(ref.repo, signal), fetchTree(ref.repo, commit, signal)])
      let readme = ''
      try {
        readme = (await fetchReadme(ref.repo, commit, signal)) ?? ''
      } catch {
        readme = '' // card fetch failures never fail resolve() either
      }
      const card = parseHfCard(readme)
      return toResolution({ repo: ref.repo, commit, model, tree, card, requestedPath: ref.path, origin })
    },

    // Hugging Face has no by-hash lookup (Civitai only, per ports.ts) — `byHash` is left undefined.

    /** The whole page: the Hub's own model JSON and the README text. No gallery endpoint exists (its example images are the card's own, already pulled into `resolution.meta.images`), so `gallery` stays empty. */
    async page(ref: Reference, options: { signal?: AbortSignal; galleryLimit: number }): Promise<SourcePage> {
      if (ref.source !== 'hf') throw new Error(`huggingface source cannot resolve a '${ref.source}' reference`)
      void options.galleryLimit // no gallery to bound
      const commit = await resolveCommit(ref.repo, ref.revision, options.signal)
      const model = await getModel(ref.repo, options.signal)
      // a repo without a README has none (null); any other failure fails the page, so a resync never stores a partial one
      const readme = (await fetchReadme(ref.repo, commit, options.signal)) ?? undefined
      return {
        schema: 1,
        source: 'hf',
        fetchedAt: new Date().toISOString(),
        url: `${origin}/${ref.repo}`,
        raw: model,
        readme,
        gallery: [],
      }
    },

    bytes(file: RemoteFile): ByteSource {
      const inner = rangedByteSource(http, { name: file.name, size: file.size, sha256: file.sha256, gitOid: file.gitOid, url: () => file.url })
      return wrapGatedRepo(inner, apiOrigin)
    },

    pageTexts: hfPageTexts,
    pageBaseModels: hfPageBaseModels,
  }

  return source
}

/** The README, labelled, when the page has one — the only source text the Hub gives us (`core/src/sizes.ts`'s "card" step). */
export function hfPageTexts(page: SourcePage): { label: string; url?: string; text: string }[] {
  return page.readme ? [{ label: 'Hugging Face model card', url: page.url, text: page.readme }] : []
}

/** The Hub's `cardData.base_model` (a repo id, or several) for the page's model. */
export function hfPageBaseModels(page: SourcePage): string[] {
  const model = page.raw as HfModel
  const baseModel = model.cardData?.base_model
  if (!baseModel) return []
  return Array.isArray(baseModel) ? baseModel : [baseModel]
}

/** A gated repo the caller hasn't been granted (or isn't authenticated for) denies straight from
 *  huggingface.co, with no redirect — turned into a clearer message than a bare HttpError. */
function wrapGatedRepo(source: ByteSource, hfOrigin: string): ByteSource {
  return {
    ...source,
    async get(range, signal, onWait) {
      try {
        return await source.get(range, signal, onWait)
      } catch (error) {
        if (error instanceof HttpError && (error.status === 401 || error.status === 403) && error.url.startsWith(hfOrigin)) {
          throw new Error(
            `Hugging Face returned HTTP ${error.status}. This repo may be gated — accept its terms on huggingface.co, ` +
              'or configure a token with access to it.',
          )
        }
        throw error
      }
    },
  }
}
