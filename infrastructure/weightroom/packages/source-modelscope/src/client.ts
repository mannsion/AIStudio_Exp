import { createHttp, HttpError, rangedByteSource, snippet } from '../../http/mod.ts'
import type { Http } from '../../http/mod.ts'
import { contentRatingOf, fallbackVocabulary } from '../../core/mod.ts'
import type {
  ByteSource, Reference, RemoteFile, Resolution, SearchPage, SearchQuery, SourcePage, SourceVocabulary, VocabularySource,
} from '../../core/mod.ts'
import { latestCommitOf, toModelDetail, toResolution, toSearchHit } from './mapping.ts'
import { buildModelScopeSearchBody, msCursorNext } from './query.ts'
import type { ModelScopeDetailResponse, ModelScopeFilesResponse, ModelScopeModel, ModelScopeRepoFile, ModelScopeSearchResponse } from './wire.ts'

export type ModelScopeSourceOptions = {
  token?: string
  baseUrl?: string
  http?: Http
  gate?: { maxConcurrent?: number; minIntervalMs?: number }
}

export const MODELSCOPE_GATE = { maxConcurrent: 4, minIntervalMs: 0 }

const DEFAULT_BASE_URL = 'https://modelscope.cn'

export function createModelScopeSource(options: ModelScopeSourceOptions = {}): VocabularySource {
  const origin = (options.baseUrl ?? DEFAULT_BASE_URL).replace(/\/+$/, '')
  const apiOrigin = new URL(origin).origin
  const http = options.http ?? createHttp({
    userAgent: 'weightroom/0.1 (+modelscope source)',
    hosts: { [new URL(apiOrigin).host]: { ...MODELSCOPE_GATE, ...options.gate } },
    auth: options.token ? [{ origin: apiOrigin, header: 'Authorization', value: `Bearer ${options.token}` }] : [],
  })

  async function requestJson<T>(url: string, init: RequestInit = {}, signal?: AbortSignal): Promise<T> {
    const response = await http.request(url, { ...init, signal, retry: true })
    if (!response.ok) throw new HttpError(response.status, response.url || url, await snippet(response))
    return (await response.json()) as T
  }

  async function searchModels(body: ReturnType<typeof buildModelScopeSearchBody>, signal?: AbortSignal): Promise<ModelScopeSearchResponse> {
    return await requestJson<ModelScopeSearchResponse>(`${origin}/api/v1/dolphin/models`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }, signal)
  }

  async function getModel(repo: string, signal?: AbortSignal): Promise<ModelScopeModel> {
    const res = await requestJson<ModelScopeDetailResponse>(`${origin}/api/v1/models/${repo}`, {}, signal)
    if (!res.Data) throw new Error(`ModelScope returned no data for ${repo}`)
    return res.Data
  }

  async function getBlobs(repo: string, revision: string | undefined, signal?: AbortSignal): Promise<ModelScopeRepoFile[]> {
    const rev = encodeURIComponent(revision ?? 'master')
    const res = await requestJson<ModelScopeFilesResponse>(
      `${origin}/api/v1/models/${repo}/repo/files?Recursive=True&Revision=${rev}`,
      {},
      signal,
    )
    return (res.Data?.Files ?? []).filter((entry) => entry.Type === 'blob')
  }

  const source: VocabularySource = {
    id: 'modelscope',

    async search(query: SearchQuery, signal?: AbortSignal): Promise<SearchPage> {
      if (query.source !== 'modelscope') throw new Error(`modelscope source cannot run a '${query.source}' search`)
      const adultOnly = query.nsfw === true && contentRatingOf(query.rating) !== 'all'
      if (adultOnly) return { hits: [], next: null }
      const body = buildModelScopeSearchBody(query)
      const res = await searchModels(body, signal)
      const models = res.Data?.Model?.Models ?? []
      const total = res.Data?.Model?.TotalCount
      const hits = models.map((model) => toSearchHit(model, origin))
      return {
        hits,
        next: msCursorNext(query, body.PageNumber, body.PageSize, models.length, total),
        ...(total !== undefined ? { total } : {}),
      }
    },

    async vocabulary(signal?: AbortSignal): Promise<SourceVocabulary> {
      try {
        const res = await searchModels({ PageSize: 1, PageNumber: 1, SortBy: 'DownloadsCount' }, signal)
        const fallback = fallbackVocabulary('modelscope') as Extract<SourceVocabulary, { source: 'modelscope' }>
        const agg = res.Data?.FiledAgg
        const libraries = (agg?.libraries ?? []).map((entry) => ({ id: entry.Value, label: entry.Value }))
        const licenses = (agg?.license ?? []).map((entry) => ({ id: entry.Value, label: entry.Value }))
        return {
          source: 'modelscope',
          tasks: fallback.tasks,
          libraries: libraries.length ? libraries : fallback.libraries,
          licenses: licenses.length ? licenses : fallback.licenses,
        }
      } catch (error) {
        if (signal?.aborted) throw error
        return fallbackVocabulary('modelscope')
      }
    },

    async detail(id: string, signal?: AbortSignal) {
      const model = await getModel(id, signal)
      const blobs = await getBlobs(id, model.Revision, signal)
      return toModelDetail(model, blobs, origin)
    },

    async resolve(ref: Reference, signal?: AbortSignal): Promise<Resolution> {
      if (ref.source !== 'modelscope') throw new Error(`modelscope source cannot resolve a '${ref.source}' reference`)
      const model = await getModel(ref.repo, signal)
      const blobs = await getBlobs(ref.repo, ref.revision ?? model.Revision, signal)
      const commit = ref.revision ?? latestCommitOf(model, blobs)
      return toResolution({ repo: ref.repo, commit, model, blobs, requestedPath: ref.path, origin })
    },

    async page(ref: Reference, options: { signal?: AbortSignal; galleryLimit: number }): Promise<SourcePage> {
      if (ref.source !== 'modelscope') throw new Error(`modelscope source cannot resolve a '${ref.source}' reference`)
      void options.galleryLimit
      const model = await getModel(ref.repo, options.signal)
      return {
        schema: 1,
        source: 'modelscope',
        fetchedAt: new Date().toISOString(),
        url: `${origin}/models/${ref.repo}`,
        raw: model,
        readme: model.ReadMeContent ?? undefined,
        gallery: [],
      }
    },

    bytes(file: RemoteFile): ByteSource {
      return rangedByteSource(http, { name: file.name, size: file.size, sha256: file.sha256, url: () => file.url })
    },

    pageTexts: msPageTexts,
    pageBaseModels: msPageBaseModels,
  }

  return source
}

export function msPageTexts(page: SourcePage): { label: string; url?: string; text: string }[] {
  return page.readme ? [{ label: 'ModelScope model card', url: page.url, text: page.readme }] : []
}

export function msPageBaseModels(page: SourcePage): string[] {
  const model = page.raw as ModelScopeModel
  const base = model.BaseModel
  if (!base) return []
  return Array.isArray(base) ? base.filter(Boolean) : [base]
}
