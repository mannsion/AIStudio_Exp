import type {
  Claim, Format, Job, JobProgress, Kind, LoraVariant, ModelDetail, ModelRecord, ModelSummary, Precision, Reference,
  RegisterInput, RemoteFile, RemoteImage, Resolution, SearchPage, SearchQuery, SourceCallOptions, SourceId, SourcePage, SourceVocabulary, ViewLink,
} from './types.ts'
import type { WeightroomConfiguration } from './configuration.ts'
import type { ModelProfile } from './profile.ts'

/**
 * The seams between packages. Each package implements its side; nothing else
 * reaches into another package's internals.
 *
 *   formats  ← reads any RangeReader (local file, remote ByteSource)
 *   sources  → Source (search, detail, resolve, byHash, bytes)
 *   transfer → downloads a ByteSource to a file, resumably
 *   library  → the weightroom home: records, store, views, install, verify
 *   server   → jobs + HTTP API over all of the above
 */

// --- Bytes ------------------------------------------------------------------------------------

/** Random access to bytes (local file or ranged HTTP). Used by formats' header readers. */
export type RangeReader = {
  name: string
  size: number | null
  /** read `length` bytes at `offset` (fewer only at end of data) */
  read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>
}

/**
 * A remote body a source knows how to fetch: auth by origin, redirects to
 * signed storage, and refresh of expired signed URLs are the source's
 * business. `get(null)` fetches the whole body; a range is inclusive.
 */
export type ByteSource = {
  name: string
  size: number | null
  sha256: string | null
  /** git blob SHA-1 when the source has no SHA-256 (HF small files) */
  gitOid?: string
  /** `onWait` hears every pause before a retry (a rate limit and its Retry-After, a timeout), so a caller can say why nothing arrives. */
  get(range: { start: number; end: number } | null, signal: AbortSignal, onWait?: (wait: TransferWait) => void): Promise<Response>
  /** How many ranges of one file the host takes at once without throttling (Civitai: 2); the transfer's default otherwise. */
  maxConcurrentRanges?: number
  /** The size of one range, for a host that limits how many requests it takes (Civitai: large ranges, few requests); the transfer's default otherwise. */
  rangeSize?: number
}

/** Why a transfer is not receiving data now and when it tries again (`untilMs`, epoch ms; null when it is unknown). */
export type TransferWait = { reason: string; untilMs: number | null }

// --- Formats -----------------------------------------------------------------------------------

/** What reading a file's header tells us. */
export type Inspection = {
  format: Format
  precision: Precision | null
  /** total parameters when countable */
  parameters: number | null
  kind?: Kind
  variant?: LoraVariant
  /** evidence from the header (signatures, GGUF architecture, dtypes, metadata) */
  claims: Claim[]
  safetensors?: { tensorCount: number; metadata: Record<string, string>; keySample: string[] }
  /** the prediction keys of a safetensors header (`predictionFromTensors` in formats/src/signatures.ts); absent for other formats */
  prediction?: { prediction: 'v' | 'eps'; zsnr: boolean; predictionKeys: boolean }
  gguf?: { architecture?: string; basename?: string; name?: string; sizeLabel?: string; fileType?: string; contextLength?: number; quantization?: string }
}

// --- Sources -----------------------------------------------------------------------------------

export interface Source {
  readonly id: SourceId
  /**
   * a query in this source's vocabulary (`query.source === id`); anything else is refused. `options` are for weightroom's
   * source cache (server/src/source-cache.ts), which answers searches, details and vocabularies from disk while they
   * are fresh; a source itself ignores them.
   */
  search(query: SearchQuery, signal?: AbortSignal, options?: SourceCallOptions): Promise<SearchPage>
  /** what this source can be searched by, live from the source; without it (or when it fails) `fallbackVocabulary` in core/src/search.ts */
  vocabulary?(signal?: AbortSignal, options?: SourceCallOptions): Promise<SourceVocabulary>
  detail(id: string, signal?: AbortSignal, options?: SourceCallOptions): Promise<ModelDetail>
  /** Pin a reference to one version/revision and list its files (with a default selection). */
  resolve(ref: Reference, signal?: AbortSignal): Promise<Resolution>
  /** How to fetch one of a resolution's files. */
  bytes(file: RemoteFile): ByteSource
  /**
   * The whole source page for a reference's model (every version's raw JSON, a README when the
   * source has one, and the resolved version's gallery with generation meta, paged up to
   * `galleryLimit`). Optional for sources with no page (a plain URL); install then skips the page
   * and resync fails for that record.
   */
  page?(ref: Reference, options: { signal?: AbortSignal; galleryLimit: number }): Promise<SourcePage>
  /** The model's own source text, best evidence first (version notes before the model description, a README) — `core/src/sizes.ts`'s `statedSizes` reads these for the "card" step. */
  pageTexts?(page: SourcePage): { label: string; url?: string; text: string }[]
  /** The source's own base-model string(s) for the page's model (Civitai `baseModel`, HF `cardData.base_model`) — fed to `sizesFor`'s `baseModels`. */
  pageBaseModels?(page: SourcePage): string[]
}

/** A source that publishes its own search vocabulary (both real sources do). */
export type VocabularySource = Source & Required<Pick<Source, 'vocabulary'>>

/** `url` fetches a plain URL's bytes: it has no search, page or anything else a real source has. */
export type Sources = Partial<Record<SourceId, Source>> & { url?: Pick<Source, 'bytes'> }

/** Fetch a remote image (thumbnails, model media) through the shared HTTP layer, size-capped. */
export type MediaFetcher = (url: string, signal?: AbortSignal) => Promise<{ bytes: Uint8Array; contentType: string }>

// --- Transfer -----------------------------------------------------------------------------------

export type FileProgress = {
  /** logical bytes written and verified-so-far */
  bytesDone: number
  bytesTotal: number | null
  /** raw bytes received (equals bytesDone without compression) */
  wireBytes: number
  stage: 'downloading' | 'verifying' | 'done'
}

export type TransferRequest = {
  source: ByteSource
  /** absolute final path; written by atomic rename after verification */
  dest: string
  /** absolute directory for `.partial` + state files; same filesystem as `dest` */
  partialDir: string
  rangeSize?: number
  maxConcurrentRanges?: number
  onProgress?: (progress: FileProgress) => void
  /** A wait before a retry starts (`TransferWait`), and ends (null) once data flows again. */
  onWait?: (wait: TransferWait | null) => void
}

export type TransferResult = { path: string; size: number; sha256: string; resumed: boolean; reused: boolean }

// --- Library -----------------------------------------------------------------------------------

export type LibraryQuery = {
  q?: string
  kind?: Kind
  family?: string
  /** includes descendants of the family lineage */
  lineage?: boolean
  /** with `lineage`, also the families a target takes as compatible for each model's kind (H3 video LoRAs under H3 Image) */
  compatible?: boolean
  source?: ModelRecord['source']['type']
  tag?: string
  target?: string
  view?: ViewLink['view']
  sort?: 'name' | 'newest' | 'size'
  limit?: number
  offset?: number
  /** bypass the host's configured scope (the CLI, a UI "Show all") */
  all?: boolean
}

export type Facets = {
  kinds: Partial<Record<Kind, number>>
  families: Record<string, number>
  sources: Record<string, number>
}

export type LibraryPage = { items: ModelSummary[]; total: number; facets: Facets }

/**
 * An overrides patch: only the keys present are touched; a key set to `null` clears it, a key
 * left out keeps the record's current value. (`ModelRecord['overrides']`'s own fields are never
 * `null` — a record either has an override or doesn't — so the patch needs its own, wider type.)
 */
export type OverridesPatch = { [K in keyof ModelRecord['overrides']]?: ModelRecord['overrides'][K] | null }

export type RecordPatch = Partial<Pick<ModelRecord, 'tags' | 'triggerWords' | 'notes' | 'name'>> & { overrides?: OverridesPatch }

export type ViewSyncResult = { view: ViewLink['view']; created: number; removed: number; unchanged: number; errors: { path: string; error: string }[] }

export type WeightroomConfig = {
  schema: 1
  id: string
  views: Record<ViewLink['view'], { mode: 'symlink' | 'hardlink' }>
  /** family id → subfolder under a ComfyUI kind folder for new downloads (default: the family id) */
  familyDirs: Record<string, string>
  /** the host app's configuration (`PUT /api/configure`, core/src/configuration.ts); absent: never configured */
  hostConfiguration?: WeightroomConfiguration
  /** the whole-page feature's bounds; absent: the default (100 gallery images). */
  page?: { galleryImages: number }
}

export type ProgressSink = (progress: Partial<JobProgress>) => void

/** The assistant's bounds as the server's AI settings store them (all optional; unset ones are discovered or defaulted). */
export type AssistantBounds = {
  /** the model's context window in tokens; unset: what the provider reports, else 32768 */
  contextTokens?: number
  /** tokens kept free for the answer; unset: what the provider reports, else 8192 */
  answerTokens?: number
  /** most characters of page text one run reads (default 120000) */
  inputChars?: number
  /** one model call, in seconds (default 600) */
  timeoutSeconds?: number
  /** attempts per learn for a transient failure (default 3) */
  attempts?: number
  /** waits between attempts in seconds; the last repeats (default 5, 30, 120) */
  backoffSeconds?: number[]
  /** records learned at once, across all learn jobs (default 1) */
  concurrency?: number
}

/**
 * The model assistant as the library drives it (packages/assistant implements `learnModel`; tests
 * pass a stub). `config` is the assistant's provider, model and credential, resolved per call from the server's
 * AI settings (the key is never returned by the API).
 */
export type AssistantLimits = {
  /** the assistant model's context window in tokens */
  contextTokens: number
  /** tokens kept free for its answer (reasoning models think inside it) */
  answerTokens: number
  /** most characters of page text one run reads; also capped by what the context leaves room for */
  inputChars?: number
  /** one model call, in milliseconds */
  timeoutMs: number
  /** attempts per learn for a transient failure (timeout, network, 5xx) */
  attempts: number
  /** waits between attempts in milliseconds; the last one repeats */
  backoffMs: number[]
  /** records learned at once (the local model server usually takes one request at a time) */
  concurrency: number
}

export type LearnDeps = {
  learnModel(input: {
    record: ModelRecord
    page: SourcePage | null
    card: string | null
    fetch: typeof fetch
    config: { baseUrl: string; model: string; apiKey: string }
    limits?: AssistantLimits
    signal: AbortSignal
  }): Promise<{ profile: ModelProfile | null; error?: string; transient?: boolean }>
  config: { baseUrl: string; model: string; apiKey: string }
  fetch?: typeof fetch
  limits?: AssistantLimits
  /** waits between attempts in milliseconds (tests); absent: `limits.backoffMs`, else 2 s then 8 s */
  backoffMs?: number[]
}

/** The library service the server and CLI drive. Implemented in packages/library. */
export interface LibraryApi {
  readonly home: string
  readonly config: WeightroomConfig
  list(query: LibraryQuery): Promise<LibraryPage>
  get(id: string): Promise<ModelRecord | null>
  update(id: string, patch: RecordPatch): Promise<ModelRecord>
  remove(id: string, options: { files: boolean }): Promise<void>
  /** every record on disk (not the index's summaries): what Storage measures */
  allRecords(): Promise<ModelRecord[]>
  /** what the views were last made of: each entry (relative to its view) and the record it belongs to */
  viewEntries(): { view: ViewLink['view']; entryPath: string; recordId: string }[]
  /**
   * `remove` for several records: each with its converted copies, files and all, the views synced once at the end (also when one
   * fails or `signal` aborts); `each` hears every record as it goes. Storage's removal.
   */
  removeAll(ids: string[], options: { each?: (record: ModelRecord) => void; signal?: AbortSignal }): Promise<void>
  findBySha256(sha256: string): Promise<ModelRecord | null>
  /** Download and install a resolution's selected files, then write card and media. */
  install(resolution: Resolution, options: {
    /** record id to use; stable per download job so a paused/restarted job resumes its partials */
    id?: string
    /** where the model appears in its view, overriding the kind/family default — the exact name a workflow loads (e.g. { view: 'comfyui', folder: 'diffusion_models', name: 'qwen_image_2.1_bf16.safetensors' }) */
    link?: ViewLink
    /** keep the selected files together as one folder model (format 'folder', linked as a directory), e.g. an HF repo snapshot a custom node loads as a whole */
    asFolder?: boolean
    /** take files from a local folder instead of downloading them when their size and sha256 match the source's (metadata still comes from the source); `move` removes the local copies */
    from?: { dir: string; move: boolean }
    files?: string[]; sources: Sources; media: MediaFetcher; progress: ProgressSink; signal: AbortSignal
  }): Promise<ModelRecord>
  /**
   * Re-resolve a record's pinned source (same model, same version) and rebuild its page, card,
   * description, triggerWords, tags, baseModel, license, creator, stats, nsfw and media from the
   * fresh source; keeps the user's overrides, notes, files, classification, links and origin.
   * Fails when the source or its page cannot be fetched; media is swapped in only when some arrived — a failed resync loses nothing.
   */
  resync(id: string, options: { sources: Sources; media: MediaFetcher; signal: AbortSignal }): Promise<ModelRecord>
  /** add a view link to a record (another exact name a workflow loads it by); idempotent; syncs views */
  addLink(id: string, link: ViewLink): Promise<ModelRecord>
  /** switch views between symlinks and hard links, save the config and resync */
  setViewModes(modes: Partial<Record<ViewLink['view'], 'symlink' | 'hardlink'>>): Promise<ViewSyncResult[]>
  /** save the host's configuration (`PUT /api/configure`), persisted in `weightroom.json` beside the view modes */
  setHostConfiguration(configuration: WeightroomConfiguration): Promise<void>
  /**
   * Run the assistant on one record and keep `profile` and `learning` on it. A transient failure retries with
   * backoff up to `limits.attempts` (default 3); a permanent one stops at once; then `learning.state` is `failed`.
   * An abort (pause, shutdown, cancel) puts the record back to `pending` and rethrows; a record whose inputs have not changed since its
   * profile was written is left alone unless `force`. Never throws for an assistant failure.
   */
  learn(id: string, options: { assistant: LearnDeps; force?: boolean; signal: AbortSignal }): Promise<ModelRecord>
  /**
   * ids of the records whose profile is missing, stale (its page was fetched after the profile), failed or interrupted.
   * `skipPermanent` leaves out those whose last failure was permanent (the backfill; only an explicit re-learn retries them);
   * `all` lists every learnable record (a forced re-learn of the library).
   */
  needsLearning(options?: { skipPermanent?: boolean; all?: boolean }): Promise<string[]>
  verify(ids: string[] | 'all', options: { progress: ProgressSink; signal: AbortSignal }): Promise<{ ok: string[]; failed: { id: string; error: string }[] }>
  syncViews(): Promise<ViewSyncResult[]>
  /** absolute path of a file under the home (validated to stay inside it) */
  resolvePath(relative: string): string
  /** the converted copy of a record by a `variants.json` recipe, when one was made */
  variantOf(id: string, recipe: string): Promise<ModelRecord | null>
  /** why a recipe cannot convert a record, in words, or null when it can */
  conversionProblem(id: string, recipe: string, signal?: AbortSignal): Promise<string | null>
  /** convert a record by a recipe (or return the copy already made), kept beside it as its own record (`origin.via: 'convert'`) */
  convert(id: string, recipe: string, options: { progress: ProgressSink; signal: AbortSignal }): Promise<ModelRecord>
  /**
   * Register a LoRA forged in AIStudio (`source: { type: 'local', by: 'aistudio-forge' }`, `origin.via: 'forge'`): `input.file`
   * (and its example media) are paths under `<home>/inbox/`. Hashes the file, moves it into `store/<id>/`, copies the media,
   * writes the record and a card with a "Lineage" section, and links the views. Refuses a path outside the inbox, a kind other
   * than `lora`, and a sha256 already in the library; a failure leaves the file where it was.
   */
  register(input: RegisterInput, options: { progress: ProgressSink; signal: AbortSignal }): Promise<ModelRecord>
}

/** Jobs as the server keeps them (persisted). */
export type JobStore = {
  create(job: Omit<Job, 'id' | 'createdAt' | 'state' | 'progress' | 'modelIds'>): Job
  get(id: string): Job | null
  list(filter?: { state?: Job['state'][]; type?: Job['type'] }): Job[]
  update(id: string, patch: Partial<Job>): Job
  remove(id: string): void
}
