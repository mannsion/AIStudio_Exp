import { createClient as createNativeClient, type WeightroomClient as NativeWeightroomClient } from '../../../../../infrastructure/weightroom/packages/client/mod'
import { createConductorTransport } from '../conductor/transport'
import type {
  DownloadRequest, EnsureItem, EnsureResponse, Health, ModelPage, ModelView, RegisterRequest, RegisterResponse, SourcePage, Taxonomy, UsageResponse, VariantResponse,
} from '../../../../../infrastructure/weightroom/packages/server/src/contract'
import type { Job, JobState, ModelRecord, ResearchNote } from '../../../../../infrastructure/weightroom/packages/core/src/types'
import type { StorageReport } from '../../../../../infrastructure/weightroom/packages/core/src/storage'
import type { ModelSizes } from '../../../../../infrastructure/weightroom/packages/core/src/sizes'
import type { WeightroomConfiguration as VendorWeightroomConfiguration } from '../../../../../infrastructure/weightroom/packages/core/src/configuration'
import { gatewayBaseUrl } from '../services/local-service'
import { readPolicies } from '../policies/store'
import type { AppPolicies } from '../../lib/policies/schema'
import { storage } from '../storage/service'
import type { WeightroomConfiguration } from '../../lib/engines/weightroom'

// The configuration body/response is the vendor's own type; re-exported so callers (configure.ts) never
// import across the submodule boundary themselves. Our `WeightroomConfiguration` (lib/engines/weightroom.ts)
// is a structural subset of it, so it is accepted directly.
export type { VendorWeightroomConfiguration }

/** Shared model-library transport. Conductor brokers the token from the verified running library. */
export type { DownloadRequest, EnsureItem, EnsureResponse, Health, Job, JobState, ModelPage, ModelSizes, ModelView, RegisterRequest, RegisterResponse, SourcePage, Taxonomy, VariantResponse }

/** One parent of a saved merge, as `POST api/models/local` takes it (`via: 'merge'`); `sha256` ties it to its file. */
export type MergeParentBody = {
  sha256: string; record?: string; ref?: string; name: string; version?: string
  role: 'base' | 'model' | 'lora' | 'text-encoder' | 'vae'; kind?: string; family?: string; weight?: number; detail?: string
}
/** `POST api/models/local` for a merge written to `<home>/inbox/merge/`: Weightroom adds the lineage, the parents' cards and what the parents lend (trigger words, sampling, sizes). */
export type MergeRegisterRequest = {
  via: 'merge'
  file: string
  kind: 'checkpoint' | 'diffusion-model' | 'text-encoder' | 'vae' | 'lora'
  name: string; version?: string; description?: string; card?: string; family: string; baseModel?: string
  triggerWords?: string[]; tags?: string[]; nsfw?: boolean
  parents: MergeParentBody[]
  recipe?: Record<string, unknown>
  media?: { path: string; meta?: Record<string, unknown>; nsfwLevel?: number }[]
}
/** `GET api/models/:id/tensors`: each file's safetensors header (names, dtypes, shapes), no weights. */
export type ModelTensors = {
  files: { name: string; path: string; format: string; precision: string | null; metadata: Record<string, string>; tensors: { name: string; dtype: string; shape: number[] }[] }[]
}
/** One conversion recipe of `GET api/variants` (`variants.json`): what it makes and for which families, with the layers it quantizes. */
export type VariantRecipeInfo = {
  id: string; label: string; description: string; suffix: string
  families: Record<string, { kinds: string[]; layers: string[] }>
}
export type WeightroomConfig = { baseUrl: string; token: string | null; tokenProblem: string | null }

export const WEIGHTROOM_URL_ENV = 'AISTUDIO_WEIGHTROOM_URL'
export const WEIGHTROOM_TOKEN_ENV = 'AISTUDIO_WEIGHTROOM_TOKEN'
/** How to start weightroom, for messages that need it (start-desktop.ps1 starts it with the app). */
export const START_WEIGHTROOM_COMMAND = 'Open runtime setup and start the model library'

export class WeightroomUnavailableError extends Error {
  constructor(message = "Weightroom isn't answering.") {
    super(message)
    this.name = 'WeightroomUnavailableError'
  }
}

/** When the app last asked Conductor to bring Weightroom back (process-wide; at most once every three minutes). */
let healedAt = 0

/**
 * Weightroom stopped answering: Conductor is asked to restart it when its status says it is down (unhealthy, stopped or
 * missing; never while it starts), at most once every three minutes, in the background. Work goes on without it meanwhile
 * (the catalogs' last-known lists, runs whose files are on disk).
 */
export function healWeightroom(): void {
  const now = Date.now()
  if (now - healedAt < 180_000) return
  healedAt = now
  void (async () => {
    const { conductorControl } = await import('../startup/conductor')
    const service = (await conductorControl.status()).services.find((item) => item.id === 'weightroom')
    if (!service || !['unhealthy', 'stopped', 'missing'].includes(service.state)) return
    console.warn(`[weightroom] not answering (${service.state}): asking Conductor to restart it`)
    await conductorControl.start({ services: ['weightroom'], restart: ['weightroom'] })
  })().catch((error) => console.warn('[weightroom] restart failed:', error instanceof Error ? error.message : error))
}

export class WeightroomRequestError extends Error {
  constructor(readonly status: number, message: string) {
    super(message)
    this.name = 'WeightroomRequestError'
  }
}

const broker = createConductorTransport()
export type WeightroomAccess = { routePath: string; token: string; home: string; identity: string }

// The access check does a docker inspect and reads the token out of the running container; cache it
// until a request is refused (401/403, so a stale token is retried once) or the global store's
// identity changes (a cheap local call, unlike the broker round-trip).
let cachedAccess: { incarnation: string; access: WeightroomAccess } | null = null

async function globalStoreIncarnation(): Promise<string> {
  const store = storage.globalStore()
  return store.incarnation ?? store.key
}

async function freshWeightroomAccess(): Promise<WeightroomAccess> {
  const access = await broker<WeightroomAccess>('/setup/weightroom/access')
  try { cachedAccess = { incarnation: await globalStoreIncarnation(), access } } catch { cachedAccess = null }
  return access
}

/** Server-only authenticated broker; validates the running container and its exact library bind. */
export async function weightroomAccess(): Promise<WeightroomAccess> {
  if (cachedAccess) {
    try {
      if (await globalStoreIncarnation() === cachedAccess.incarnation) return cachedAccess.access
    } catch { /* fall through to a fresh check */ }
  }
  return await freshWeightroomAccess()
}

/** Drop the cached access so the next call re-checks the running container (a request came back unauthorized). */
export function invalidateWeightroomAccess() { cachedAccess = null }

export async function weightroomHome(): Promise<string> { return (await weightroomAccess()).home }
export async function weightroomToken(): Promise<{ ok: true; token: string } | { ok: false; error: string }> {
  try { return { ok: true, token: (await weightroomAccess()).token } }
  catch { return { ok: false, error: 'Start and verify the model library in setup.' } }
}
export async function weightroomConfig(): Promise<WeightroomConfig> {
  try { const access = await weightroomAccess(); return { baseUrl: `${gatewayBaseUrl()}${access.routePath}`, token: access.token, tokenProblem: null } }
  catch { return { baseUrl: `${gatewayBaseUrl()}/weightroom`, token: null, tokenProblem: 'Start and verify the model library in setup.' } }
}
/**
 * Complete vendor client for setup search/resolve, models and the model scout; credentials never reach the browser.
 * `timeoutMs` replaces the usual deadline per request (`requests.weightroomMs`): a scout's survey waits its turn behind
 * Weightroom's request gate to Civitai and the Hub.
 */
export async function runtimeWeightroom(options: { timeoutMs?: number } = {}): Promise<NativeWeightroomClient> {
  const access = await weightroomAccess()
  const timeout = options.timeoutMs ?? (await readPolicies()).requests.weightroomMs
  return createNativeClient({ baseUrl: `${gatewayBaseUrl()}${access.routePath}`, token: access.token,
    fetch: (url, init) => fetch(url, { ...init, redirect: 'error', signal: init?.signal ? AbortSignal.any([init.signal, AbortSignal.timeout(timeout)]) : AbortSignal.timeout(timeout) }) })
}

export type JobsQuery = { type?: 'download' | 'verify' | 'views' | 'convert'; state?: JobState[] }
/** `family` also matches the family's descendants (illustrious → noobai) unless `lineage` is false. */
export type ModelsQuery = {
  target?: string; view?: 'comfyui' | 'llm'; kind?: string; family?: string; lineage?: boolean; sort?: 'name' | 'newest' | 'size'; limit?: number
}

export type WeightroomClient = {
  health(): Promise<Health>
  download(body: DownloadRequest): Promise<Job>
  /** `POST api/ensure`: make the items present (or, with `dryRun`, only report what is there). */
  ensure(models: EnsureItem[], options?: { dryRun?: boolean }): Promise<EnsureResponse>
  jobs(query?: JobsQuery): Promise<Job[]>
  /** `GET api/jobs/:id`: one job as it stands now. */
  job(id: string): Promise<Job>
  /** `POST api/models/local`: register a LoRA forged in AIStudio (`file` and each `media[].path` are relative to Weightroom's inbox); follow the returned job (`waitForJob`), whose `modelIds[0]` is the new record once done. */
  registerLocal(body: RegisterRequest | MergeRegisterRequest): Promise<RegisterResponse>
  models(query?: ModelsQuery): Promise<ModelPage>
  /** One model: its record (description, tags, trigger words) and media with their generation metadata. */
  model(id: string): Promise<ModelView>
  /** The model page's text (Civitai description, Hub README) as Markdown. */
  card(id: string): Promise<string>
  /** The whole source page Weightroom kept (`record.page` set): the source's own JSON, README, and the gallery's images with their generation data. */
  page(id: string): Promise<SourcePage>
  /** Kinds, families (with their parents) and targets. */
  taxonomy(): Promise<Taxonomy>
  /** `GET api/research/notes` for one model: the notes the model assistant wrote about the record's source model (`source`, `model`), newest first; the ones about another version of it are left out. */
  research(record: Pick<ModelRecord, 'source'>): Promise<ResearchNote[]>
  /** `PUT api/configure`: what the app supports, in Weightroom's own vocabulary (src/server/weightroom/configure.ts). */
  configure(configuration: WeightroomConfiguration): Promise<VendorWeightroomConfiguration>
  /** `GET api/configure`: the configuration Weightroom currently has ({} when never configured). */
  configuration(): Promise<VendorWeightroomConfiguration>
  /** `GET api/models/:id/tensors`: the tensor names, dtypes and shapes of the model's files (headers only); a merge reads its sources through this. */
  tensors(id: string): Promise<ModelTensors>
  /** `GET api/variants`: Weightroom's conversion recipes with the families and layers each handles. */
  variants(): Promise<VariantRecipeInfo[]>
  /** `POST api/models/:id/variants`: an installed model's converted copy by a Weightroom recipe: made, being made (its job; the first ask starts it), or why not. */
  variant(id: string, recipe: string): Promise<VariantResponse>
  /** `GET api/storage`: what the library's home holds on disk, measured (Models › Storage shows and frees it). */
  storage(): Promise<StorageReport>
  /** `POST api/usage`: the model files a run's workflow loads (names as ComfyUI's loaders take them), so Storage counts them as asked for; see `reportModelUse`. */
  reportUsage(names: string[]): Promise<UsageResponse>
}

/** A client for one resolved config; `config` is read on every request so a token written later is picked up. */
export function createWeightroomClient(config: () => Promise<WeightroomConfig> = weightroomConfig, fetchImpl: typeof fetch = fetch, policies: () => Promise<AppPolicies> = readPolicies): WeightroomClient {
  async function request<T>(path: string, init: { method?: string; body?: unknown; query?: Record<string, string | undefined>; auth?: boolean; text?: boolean } = {}, retried = false): Promise<T> {
    const { baseUrl, token, tokenProblem } = await config()
    if (init.auth !== false && !token) throw new WeightroomUnavailableError(tokenProblem ?? undefined)
    const query = new URLSearchParams(Object.entries(init.query ?? {}).filter((entry): entry is [string, string] => Boolean(entry[1])))
    const headers: Record<string, string> = {}
    if (token && init.auth !== false) headers.authorization = `Bearer ${token}`
    if (init.body !== undefined) headers['content-type'] = 'application/json'
    let response: Response
    try {
      response = await fetchImpl(`${baseUrl}/${path}${query.size ? `?${query}` : ''}`, {
        method: init.method ?? 'GET',
        headers,
        body: init.body === undefined ? undefined : JSON.stringify(init.body),
        signal: AbortSignal.timeout((await policies()).requests.weightroomMs),
      })
    } catch {
      healWeightroom()
      throw new WeightroomUnavailableError()
    }
    // the gateway answers 502/503/504 for a stopped container
    if ([502, 503, 504].includes(response.status)) {
      await response.body?.cancel()
      healWeightroom()
      throw new WeightroomUnavailableError()
    }
    if (!response.ok) {
      // A cached access may hold a token the running container no longer accepts; re-check it once.
      if ((response.status === 401 || response.status === 403) && init.auth !== false && !retried) {
        await response.body?.cancel()
        invalidateWeightroomAccess()
        return await request<T>(path, init, true)
      }
      const message = await response.json().then((body: { error?: { message?: string } }) => body.error?.message).catch(() => undefined)
      if (response.status === 401) throw new WeightroomRequestError(401, `Weightroom refused the app's token${message ? `: ${message}` : '.'}`)
      throw new WeightroomRequestError(response.status, message ?? `Weightroom request failed (${response.status}).`)
    }
    return (init.text ? await response.text() : await response.json()) as T
  }

  return {
    download: (body) => request<Job>('api/downloads', { method: 'POST', body }),
    health: () => request<Health>('api/health', { auth: false }),
    ensure: (models, options = {}) => request<EnsureResponse>('api/ensure', { method: 'POST', body: { models, dryRun: Boolean(options.dryRun) } }),
    job: (id) => request<Job>(`api/jobs/${encodeURIComponent(id)}`),
    registerLocal: (body) => request<RegisterResponse>('api/models/local', { method: 'POST', body }),
    jobs: (query = {}) => request<Job[]>('api/jobs', { query: { type: query.type, state: query.state?.join(',') } }),
    models: (query = {}) => request<ModelPage>('api/models', {
      query: {
        target: query.target, view: query.view, kind: query.kind, family: query.family, lineage: query.lineage === undefined ? undefined : String(query.lineage), sort: query.sort,
        limit: query.limit === undefined ? undefined : String(query.limit),
      },
    }),
    model: (id) => request<ModelView>(`api/models/${encodeURIComponent(id)}`),
    card: (id) => request<string>(`api/models/${encodeURIComponent(id)}/card`, { text: true }),
    page: (id) => request<SourcePage>(`api/models/${encodeURIComponent(id)}/page`),
    taxonomy: () => request<Taxonomy>('api/taxonomy'),
    research: async (record) => {
      const ref = record.source
      const found = ref.type === 'civitai' ? { source: 'civitai', model: String(ref.modelId), version: String(ref.versionId) }
        : ref.type === 'hf' || ref.type === 'modelscope' ? { source: ref.type, model: ref.repo, version: undefined } : null
      if (!found?.model) return []
      const page = await request<{ items: ResearchNote[] }>('api/research/notes', { query: { source: found.source, model: found.model, limit: '50' } })
      return page.items.filter((note) => !note.versionId || !found.version || note.versionId === found.version)
    },
    configure: (configuration) => request<VendorWeightroomConfiguration>('api/configure', { method: 'PUT', body: configuration }),
    configuration: () => request<VendorWeightroomConfiguration>('api/configure'),
    tensors: (id) => request<ModelTensors>(`api/models/${encodeURIComponent(id)}/tensors`),
    variants: async () => {
      // Weightroom answers `{ variants: [{ …, families: [{ family, kinds, layers }] }] }`; families become a map by family id
      type Listed = Omit<VariantRecipeInfo, 'families'> & { families: VariantRecipeInfo['families'] | { family: string; kinds: string[]; layers: string[] }[] }
      const body = await request<{ variants?: Listed[] } | Listed[]>('api/variants')
      const list = Array.isArray(body) ? body : body.variants ?? []
      return list.map((recipe) => ({
        ...recipe,
        families: Array.isArray(recipe.families) ? Object.fromEntries(recipe.families.map(({ family, kinds, layers }) => [family, { kinds, layers }])) : recipe.families,
      }))
    },
    variant: (id, recipe) => request<VariantResponse>(`api/models/${encodeURIComponent(id)}/variants`, { method: 'POST', body: { recipe } }),
    storage: () => request<StorageReport>('api/storage'),
    reportUsage: (names) => request<UsageResponse>('api/usage', { method: 'POST', body: { names } }),
  }
}

const FINISHED: readonly JobState[] = ['done', 'failed', 'cancelled']

/** Polls a Weightroom job until it is done, failed or cancelled (every `everyMs`, or until `signal` aborts); a failed or cancelled job throws its error. */
export async function waitForJob(client: Pick<WeightroomClient, 'job'>, id: string, options: { everyMs?: number; signal?: AbortSignal } = {}): Promise<Job> {
  const { everyMs = 500, signal } = options
  for (;;) {
    signal?.throwIfAborted()
    const job = await client.job(id)
    if (job.state === 'done') return job
    if (FINISHED.includes(job.state)) throw new Error(job.error ?? `Weightroom's job "${job.title}" ${job.state}.`)
    await new Promise<void>((resolve) => {
      const timer = setTimeout(done, everyMs)
      function done() { clearTimeout(timer); signal?.removeEventListener('abort', done); resolve() }
      signal?.addEventListener('abort', done, { once: true })
    })
  }
}

let shared: WeightroomClient | null = null

/** The app's weightroom client. */
export function weightroom(): WeightroomClient {
  return shared ??= createWeightroomClient()
}
