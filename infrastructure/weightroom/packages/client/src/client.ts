import { request, type FetchLike } from './http.ts'
import { createUrlHelpers } from './urls.ts'
import { subscribeToEvents } from './sse.ts'
import type {
  AiModels, AiProvider, AiProviderInput, AiProviderPatch, AiSettings, AiTestResult, AssistantSettingsInput,
  CatalogPage, CatalogQuery, ClearedJobs, ComfyEntry, DigestParams, DownloadRequest, EnsureRequest, EnsureResponse, Health, UsageRequest, UsageResponse, InstalledSources, JobsQuery, ModelPage,
  ModelResearch, ModelView, ModelsQuery, NotesPage, NotesQuery, RecordPatch, RegisterRequest, RegisterResponse, RemovalPlan, RemovalRequest, ResearchNote, ResearchNoteInput, ResearchRequest, ResearchResults, ResolvePreview,
  ResolveRequest, SearchParams, ServerEvent, SearchPage, SourceCallOptions, SourcePage, SourceVocabulary, StorageReport, Taxonomy, TensorsResponse, VariantResponse, VariantsResponse, ViewStatus, ViewSync,
} from '../../server/src/contract.ts'
import type { WeightroomConfiguration } from '../../core/src/configuration.ts'
import type { Job, JobState, ModelDetail, SourceId, Target, TargetPlan, ViewLink } from '../../core/src/types.ts'

export type ClientOptions = {
  /** server origin, e.g. `http://127.0.0.1:8793`; `''` (default) for same-origin relative requests */
  baseUrl?: string
  /** Bearer token for remote/non-cookie use; same-origin browser use works with no token */
  token?: string
  fetch?: FetchLike
}

export type JobActionKind = 'pause' | 'resume' | 'cancel'

export type WeightroomClient = {
  health(signal?: AbortSignal): Promise<Health>
  /** `PUT /api/configure` — what the host app supports, in weightroom's own vocabulary; scopes every other endpoint from then on */
  configure(configuration: WeightroomConfiguration, signal?: AbortSignal): Promise<WeightroomConfiguration>
  /** `GET /api/configure` — the current configuration (`{}` when never configured) */
  configuration(signal?: AbortSignal): Promise<WeightroomConfiguration>
  /** `GET /api/taxonomy` — scoped: pass `{ all: true }` to see every family/kind/target regardless of the configured scope */
  taxonomy(options?: { all?: boolean }, signal?: AbortSignal): Promise<Taxonomy>
  /**
   * `GET /api/search` — the query is in its source's vocabulary (`CivitaiSearchQuery` | `HfSearchQuery`), plus optional
   * `family`/`kind` in weightroom's own vocabulary and `all` to bypass the scope. Answered from the source cache while it
   * is fresh (`cache` says when the source gave it); `refresh` asks the source again.
   */
  search(query: SearchParams, signal?: AbortSignal, options?: SourceCallOptions): Promise<SearchPage>
  /** `GET /api/sources/:source/vocabulary` — what a source can be searched by (its types, base models, tasks, libraries, …), scoped */
  vocabulary(source: SourceId, options?: { all?: boolean } & SourceCallOptions, signal?: AbortSignal): Promise<SourceVocabulary>
  /** `GET /api/sources/:source/models/:id` — a model's page, through the source cache like a search */
  sourceModel(source: SourceId, id: string, signal?: AbortSignal, options?: SourceCallOptions): Promise<ModelDetail>
  /** `GET /api/catalog` — every model the source cache has seen in a search or a page, searched locally; scoped like a search */
  catalog(query: CatalogQuery & { all?: boolean }, signal?: AbortSignal): Promise<CatalogPage>
  /**
   * `GET /api/research/models/:source/:id` — the digest of a model's page (through the source cache) and every research
   * note about it; scoped (409 outside the scope)
   */
  research(source: SourceId, id: string, options?: DigestParams & SourceCallOptions & { all?: boolean }, signal?: AbortSignal): Promise<ModelResearch>
  /** `POST /api/research/digests` — up to 50 models' research at once; a model that cannot be read carries `error` */
  digests(request: ResearchRequest, options?: { all?: boolean }, signal?: AbortSignal): Promise<ResearchResults>
  /** `GET /api/research/notes` — research notes by words, model, verdict, author, and the noted models' family and kind; scoped */
  notes(query?: NotesQuery & { all?: boolean }, signal?: AbortSignal): Promise<NotesPage>
  /** `PUT /api/research/notes` — keep a note, replacing the one with the same model, author and topic; the model's page is read first */
  saveNote(note: ResearchNoteInput, options?: { all?: boolean }, signal?: AbortSignal): Promise<ResearchNote>
  /** `DELETE /api/research/notes/:id` */
  removeNote(id: string, signal?: AbortSignal): Promise<{ ok: true }>
  resolve(body: ResolveRequest, signal?: AbortSignal): Promise<ResolvePreview>
  /** `GET /api/models/:id/tensors` — the tensor names, dtypes and shapes of the record's safetensors files, from their headers only */
  tensors(id: string, signal?: AbortSignal): Promise<TensorsResponse>
  /** `GET /api/variants` — the conversions the library can make and the families and layers each covers */
  variants(signal?: AbortSignal): Promise<VariantsResponse>
  /** `POST /api/models/:id/variants` — a converted copy of an installed model by a core/src/variants.ts recipe: made, being made (its job), or why not */
  variant(id: string, recipe: string, signal?: AbortSignal): Promise<VariantResponse>
  download(body: DownloadRequest, signal?: AbortSignal): Promise<Job>
  /**
   * `POST /api/models/local` — register a LoRA forged in AIStudio: `file` (and each `media[].path`) is relative to `<home>/inbox/`
   * (the forge writes `forge/<name>.safetensors`). Answers `{ job }` (`job.type === 'register'`); follow the job like a download,
   * the new record's id is in `job.modelIds` once it is done. The job fails for a path outside the inbox, a kind other than
   * `lora`, or weights already in the library.
   */
  registerLocal(body: RegisterRequest, signal?: AbortSignal): Promise<RegisterResponse>
  /** `POST /api/ensure` — make a manifest's models present: downloads what's missing, links what's already stored, reports what's already there */
  ensure(body: EnsureRequest, signal?: AbortSignal): Promise<EnsureResponse>
  /** `POST /api/usage` — the model files a host's workflows loaded, as ComfyUI's loaders name them (at most 200): stamps what they match as asked for (a converted copy's source too); `matched` counts the models stamped */
  reportUsage(names: string[], signal?: AbortSignal): Promise<UsageResponse>
  /**
   * `GET /api/storage` — disk use of the home: per model what is its alone and what it shares, breakdowns by kind, family and source, the
   * leftovers (partial downloads, inbox, caches, orphans, stray links) and the disk's free space. Scoped like `models` (hidden records are counted
   * in `hidden`; `all` lists them); the measurement is kept briefly, `refresh` walks the disk again.
   */
  storage(options?: { all?: boolean; refresh?: boolean }, signal?: AbortSignal): Promise<StorageReport>
  /** `POST /api/storage/plan` — what removing these models (with their copies) and leftovers would free, shared blobs only when every sharer goes */
  storagePlan(request: RemovalRequest, signal?: AbortSignal): Promise<RemovalPlan>
  /** `POST /api/storage/remove` — the removal as a job (`type === 'remove'`; `filesDone`/`filesTotal` items, `bytesDone` freed so far); 409 naming pinned models unless `force` */
  removeStorage(request: RemovalRequest, signal?: AbortSignal): Promise<Job>
  jobs(query?: JobsQuery, signal?: AbortSignal): Promise<Job[]>
  job(id: string, signal?: AbortSignal): Promise<Job>
  jobAction(id: string, action: JobActionKind, signal?: AbortSignal): Promise<Job>
  removeJob(id: string, signal?: AbortSignal): Promise<{ ok: true }>
  /** `DELETE /api/jobs?state=…` — every finished job in these states off the list at once (default done and cancelled); the models they installed stay */
  clearJobs(states?: JobState[], signal?: AbortSignal): Promise<ClearedJobs>
  models(query?: ModelsQuery, signal?: AbortSignal): Promise<ModelPage>
  model(id: string, options?: { all?: boolean }, signal?: AbortSignal): Promise<ModelView>
  updateModel(id: string, patch: RecordPatch, signal?: AbortSignal): Promise<ModelView>
  removeModel(id: string, options?: { files?: boolean }, signal?: AbortSignal): Promise<{ ok: true }>
  cardText(id: string, signal?: AbortSignal): Promise<string>
  /** `POST /api/models/:id/resync` — re-resolve the pinned source and rebuild page/card/description/trigger words/tags/baseModel/license/creator/stats/nsfw/media; keeps overrides, notes, files, classification, links and origin */
  resync(id: string, signal?: AbortSignal): Promise<ModelView>
  /** `POST /api/models/resync` — resync every installed record that has a source, as a job with progress and failures */
  resyncAll(signal?: AbortSignal): Promise<Job>
  /** `POST /api/models/:id/learn` — have the model assistant read the model's page again and keep its profile; a job (409 when the assistant is not configured) */
  learn(id: string, signal?: AbortSignal): Promise<Job>
  /** `POST /api/learn` — learn every record whose profile is missing, stale or failed, as a job */
  learnAll(signal?: AbortSignal): Promise<Job>
  /** `GET /api/ai` — the AI providers and the model assistant's settings; never a key or token (`keySet`, `account.signedIn`) */
  ai(signal?: AbortSignal): Promise<AiSettings>
  /** `PUT /api/ai/assistant` — on/off, provider, model and bounds of the model assistant; applies live */
  updateAssistant(input: AssistantSettingsInput, signal?: AbortSignal): Promise<AiSettings>
  /** `POST /api/ai/providers` — add a provider (`apiKey` is stored server-side and never read back) */
  addAiProvider(input: AiProviderInput, signal?: AbortSignal): Promise<AiProvider>
  /** `PUT /api/ai/providers/:id` — `apiKey`: a string replaces the key, null removes it, absent keeps it */
  updateAiProvider(id: string, patch: AiProviderPatch, signal?: AbortSignal): Promise<AiProvider>
  /** `DELETE /api/ai/providers/:id` — also erases its key and sign-in */
  removeAiProvider(id: string, signal?: AbortSignal): Promise<{ ok: true }>
  /** `GET /api/ai/providers/:id/models` — the provider's own model list */
  aiModels(id: string, signal?: AbortSignal): Promise<AiModels>
  /** `POST /api/ai/providers/:id/test` — `ok` false with the reason instead of an error */
  testAiProvider(id: string, signal?: AbortSignal): Promise<AiTestResult>
  /** `POST /api/ai/providers/:id/signin` — start the account's device-code sign-in (the code to enter is in `account.login`) */
  startAiSignIn(id: string, signal?: AbortSignal): Promise<AiProvider>
  /** `DELETE /api/ai/providers/:id/signin` — cancel a running sign-in, else sign out */
  endAiSignIn(id: string, signal?: AbortSignal): Promise<AiProvider>
  /** `GET /api/models/:id/page` — the stored whole-page JSON (the source's own API JSON, README when it has one, and gallery) */
  page(id: string, signal?: AbortSignal): Promise<SourcePage>
  /** `GET /api/installed` — installed records by source model/version key (status badges) */
  installed(signal?: AbortSignal): Promise<InstalledSources>
  verify(ids?: string[], signal?: AbortSignal): Promise<Job>
  views(signal?: AbortSignal): Promise<ViewStatus[]>
  syncViews(signal?: AbortSignal): Promise<ViewSync[]>
  /** `PUT /api/views/:view` — switch one view between symlinks and hard links, then resync it */
  setViewMode(view: ViewLink['view'], mode: 'symlink' | 'hardlink', signal?: AbortSignal): Promise<ViewSync[]>
  targets(options?: { all?: boolean }, signal?: AbortSignal): Promise<Target[]>
  targetPlan(id: string, signal?: AbortSignal): Promise<TargetPlan>
  comfy(folder: string, signal?: AbortSignal): Promise<ComfyEntry[]>
  mediaUrl(path: string): string
  thumbUrl(remoteUrl: string): string
  events(onEvent: (event: ServerEvent) => void): () => void
}

/** Builds the typed client described in `packages/server/src/contract.ts`. */
export function createClient(options: ClientOptions = {}): WeightroomClient {
  const baseUrl = (options.baseUrl ?? '').replace(/\/+$/, '')
  // browsers refuse a fetch called as another object's method ("Illegal invocation"), so never store the bare global
  const fetchImpl: FetchLike = options.fetch ?? ((input, init) => globalThis.fetch(input, init))
  const http = { baseUrl, token: options.token, fetch: fetchImpl }
  const urls = createUrlHelpers(baseUrl)

  return {
    health: (signal) => request(http, 'api/health', { signal }),

    configure: (configuration, signal) => request(http, 'api/configure', { method: 'PUT', body: configuration, signal }),

    configuration: (signal) => request(http, 'api/configure', { signal }),

    taxonomy: (options, signal) => request(http, 'api/taxonomy', { query: { all: options?.all }, signal }),

    search: (query, signal, options) => request(http, 'api/search', { query: { ...query, ...(options?.refresh ? { refresh: true } : {}) }, signal }),

    vocabulary: (source, options, signal) =>
      request(http, `api/sources/${encodeURIComponent(source)}/vocabulary`, { query: { all: options?.all, ...(options?.refresh ? { refresh: true } : {}) }, signal }),

    sourceModel: (source, id, signal, options) =>
      request(http, `api/sources/${encodeURIComponent(source)}/models/${encodeURIComponent(id)}`, { query: options?.refresh ? { refresh: true } : undefined, signal }),

    catalog: (query, signal) => request(http, 'api/catalog', { query, signal }),

    research: (source, id, options, signal) =>
      request(http, `api/research/models/${encodeURIComponent(source)}/${encodeURIComponent(id)}`, {
        query: {
          terms: options?.terms, descriptionChars: options?.descriptionChars, exclude: options?.exclude, all: options?.all,
          ...(options?.refresh ? { refresh: true } : {}),
        },
        signal,
      }),

    digests: (body, options, signal) => request(http, 'api/research/digests', { method: 'POST', body, query: { all: options?.all }, signal }),

    notes: (query, signal) => request(http, 'api/research/notes', { query, signal }),

    saveNote: (note, options, signal) => request(http, 'api/research/notes', { method: 'PUT', body: note, query: { all: options?.all }, signal }),

    removeNote: (id, signal) => request(http, `api/research/notes/${encodeURIComponent(id)}`, { method: 'DELETE', signal }),

    resolve: (body, signal) => request(http, 'api/resolve', { method: 'POST', body, signal }),

    tensors: (id, signal) => request(http, `api/models/${encodeURIComponent(id)}/tensors`, { signal }),
    variants: (signal) => request(http, 'api/variants', { signal }),
    variant: (id, recipe, signal) => request(http, `api/models/${encodeURIComponent(id)}/variants`, { method: 'POST', body: { recipe }, signal }),

    registerLocal: (body, signal) => request(http, 'api/models/local', { method: 'POST', body, signal }),

    download: (body, signal) => request(http, 'api/downloads', { method: 'POST', body, signal }),

    ensure: (body, signal) => request(http, 'api/ensure', { method: 'POST', body, signal }),

    reportUsage: (names, signal) => request(http, 'api/usage', { method: 'POST', body: { names } satisfies UsageRequest, signal }),

    storage: (options, signal) => request(http, 'api/storage', { query: { all: options?.all, refresh: options?.refresh ? true : undefined }, signal }),

    storagePlan: (body, signal) => request(http, 'api/storage/plan', { method: 'POST', body, signal }),

    removeStorage: (body, signal) => request(http, 'api/storage/remove', { method: 'POST', body, signal }),

    jobs: (query, signal) => request(http, 'api/jobs', { query, signal }),

    job: (id, signal) => request(http, `api/jobs/${encodeURIComponent(id)}`, { signal }),

    jobAction: (id, action, signal) =>
      request(http, `api/jobs/${encodeURIComponent(id)}/${action}`, { method: 'POST', signal }),

    removeJob: (id, signal) => request(http, `api/jobs/${encodeURIComponent(id)}`, { method: 'DELETE', signal }),

    clearJobs: (states, signal) => request(http, 'api/jobs', { method: 'DELETE', query: { state: states ?? ['done', 'cancelled'] }, signal }),

    models: (query, signal) => request(http, 'api/models', { query, signal }),

    model: (id, options, signal) => request(http, `api/models/${encodeURIComponent(id)}`, { query: { all: options?.all }, signal }),

    updateModel: (id, patch, signal) =>
      request(http, `api/models/${encodeURIComponent(id)}`, { method: 'PATCH', body: patch, signal }),

    removeModel: (id, options, signal) =>
      request(http, `api/models/${encodeURIComponent(id)}`, {
        method: 'DELETE',
        query: { files: options?.files },
        signal,
      }),

    cardText: (id, signal) =>
      request(http, `api/models/${encodeURIComponent(id)}/card`, { signal, parse: 'text' }),


    resync: (id, signal) => request(http, `api/models/${encodeURIComponent(id)}/resync`, { method: 'POST', signal }),

    resyncAll: (signal) => request(http, 'api/models/resync', { method: 'POST', signal }),

    learn: (id, signal) => request(http, `api/models/${encodeURIComponent(id)}/learn`, { method: 'POST', signal }),

    learnAll: (signal) => request(http, 'api/learn', { method: 'POST', signal }),

    ai: (signal) => request(http, 'api/ai', { signal }),

    updateAssistant: (input, signal) => request(http, 'api/ai/assistant', { method: 'PUT', body: input, signal }),

    addAiProvider: (input, signal) => request(http, 'api/ai/providers', { method: 'POST', body: input, signal }),

    updateAiProvider: (id, patch, signal) => request(http, `api/ai/providers/${encodeURIComponent(id)}`, { method: 'PUT', body: patch, signal }),

    removeAiProvider: (id, signal) => request(http, `api/ai/providers/${encodeURIComponent(id)}`, { method: 'DELETE', signal }),

    aiModels: (id, signal) => request(http, `api/ai/providers/${encodeURIComponent(id)}/models`, { signal }),

    testAiProvider: (id, signal) => request(http, `api/ai/providers/${encodeURIComponent(id)}/test`, { method: 'POST', signal }),

    startAiSignIn: (id, signal) => request(http, `api/ai/providers/${encodeURIComponent(id)}/signin`, { method: 'POST', signal }),

    endAiSignIn: (id, signal) => request(http, `api/ai/providers/${encodeURIComponent(id)}/signin`, { method: 'DELETE', signal }),

    page: (id, signal) => request(http, `api/models/${encodeURIComponent(id)}/page`, { signal }),

    installed: (signal) => request(http, 'api/installed', { signal }),

    verify: (ids, signal) => request(http, 'api/verify', { method: 'POST', body: { ids }, signal }),

    views: (signal) => request(http, 'api/views', { signal }),

    syncViews: (signal) => request(http, 'api/views/sync', { method: 'POST', signal }),

    setViewMode: (view, mode, signal) =>
      request(http, `api/views/${encodeURIComponent(view)}`, { method: 'PUT', body: { mode }, signal }),

    targets: (options, signal) => request(http, 'api/targets', { query: { all: options?.all }, signal }),

    targetPlan: (id, signal) => request(http, `api/targets/${encodeURIComponent(id)}/plan`, { signal }),

    comfy: (folder, signal) => request(http, `api/comfyui/${encodeURIComponent(folder)}`, { signal }),

    mediaUrl: urls.mediaUrl,
    thumbUrl: urls.thumbUrl,

    events: (onEvent) => subscribeToEvents({ baseUrl, token: options.token, fetch: fetchImpl }, onEvent),
  }
}
