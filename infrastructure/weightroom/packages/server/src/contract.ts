import type { AssistantBounds, Facets, LibraryQuery, OverridesPatch, RecordPatch, ViewSyncResult } from '../../core/src/ports.ts'
import type { InstalledSources } from '../../core/src/status.ts'
import type { WeightroomConfiguration } from '../../core/src/configuration.ts'
import type { ModelSizes } from '../../core/src/sizes.ts'
import type { ModelSampling } from '../../core/src/sampling.ts'
import type { LearningState, ModelProfile } from '../../core/src/profile.ts'
import type { NsfwVerdict } from '../../core/src/nsfw.ts'
import type {
  CacheInfo, CatalogItem, CatalogPage, CatalogQuery, Classification, DigestParams, Family, Fit, Job, JobState, JobType, Kind, KindInfo, ModelDetail,
  ModelRecord, ModelResearch, ModelSummary, NotesPage, NotesQuery, NotesSummary, RegisterInput, ResearchNote, ResearchNoteInput, ResearchRequest, ResearchResults,
  ResearchVerdict, Resolution, SearchPage, SearchQuery, SourceCallOptions, SourcePage, SourceVocabulary, Target, TargetPlan, ViewLink,
} from '../../core/src/types.ts'
import type { ModelDigest } from '../../core/src/digest.ts'

/**
 * weightroom's HTTP API. The server implements it, packages/client wraps it,
 * the React hooks and the web UI use the client. Everything is JSON under
 * /api except media, thumbnails, cards (text) and the event stream.
 *
 * Auth: `Authorization: Bearer <state/api.token>` or the `weightroom_session`
 * cookie (set by GET /auth?code=<single-use login code> for the browser UI). /api/health is open.
 * Requests must come to a loopback host name (DNS-rebinding guard); state-changing
 * requests from a browser must carry an Origin of the server itself.
 *
 *   GET    /api/health                         → Health (open)
 *   PUT    /api/configure      WeightroomConfiguration → WeightroomConfiguration  (what the host supports, in weightroom's own vocabulary; scopes every endpoint below marked "scoped")
 *   GET    /api/configure                       → WeightroomConfiguration  ({} when never configured)
 *   GET    /api/taxonomy                       → Taxonomy  (scoped: only families/kinds/targets in scope)
 *   GET    /api/search?…SearchQuery            → SearchPage  (scoped; `source` picks the query shape, see below; also takes repeated `family`/`kind` in weightroom's own vocabulary, mapped per source and intersected with the scope; answered by the source cache while fresh, `refresh=1` asks the source again; `cache` says when the source gave it and whether it is stale; a hit carries `notes`, a summary of its research notes, when it has any; `next` is a page marker of this very search, `cursor` takes it back, and a marker of another search starts this one at its first page with `restarted`)
 *   GET    /api/sources/:source/vocabulary     → SourceVocabulary  (scoped: only the allowed types/base models/tasks/libraries, from the source through the source cache; `refresh=1`)
 *   GET    /api/sources/:source/models/:id     → ModelDetail  (through the source cache like a search; `refresh=1`; `cache` as on a search)
 *   GET    /api/catalog?…CatalogQuery          → CatalogPage  (scoped: every model the source cache has seen in a search or a page, searched locally without asking a source: `q` words, repeated `family` (descendants included unless `lineage=false`), `kind` and `tags`, `content` any|sfw|nsfw, `sort` match|downloads|rating|likes|updated|seen, `seenWithinHours`, `limit`, `offset`; hits carry `notes` as on a search)
 *   GET    /api/research/models/:source/:id    → ModelResearch  (scoped, 409 outside the scope: the digest of the model's page through the source cache (core/src/digest.ts: reception, versions, a plain-text description excerpt, what its examples show) and every research note about it, newest first; `terms`, `descriptionChars`, repeated `exclude`, `refresh=1`)
 *   POST   /api/research/digests  ResearchRequest → ResearchResults  (scoped: up to 50 models' research at once, in parallel through the source cache and each source's request gate; a model that cannot be read (unknown, outside the scope, the source failed) carries `error` instead)
 *   GET    /api/research/notes?…NotesQuery     → NotesPage  (scoped: best match first with `q` (topic, text, prompting), else newest first; `source`, `model`, repeated `verdict`, `author`, repeated `family` (descendants included unless `lineage=false`) and `kind` of the noted models, `limit` (≤ 200), `offset`; each note with the catalog's current item of its model)
 *   PUT    /api/research/notes  ResearchNoteInput → ResearchNote  (scoped, 409 outside the scope: keeps a note, replacing the one with the same model, author and topic; the model's page is read first, so the model must exist and `versionId` be one of its versions)
 *   DELETE /api/research/notes/:id              → { ok: true }
 *   POST   /api/resolve        ResolveRequest  → ResolvePreview  (`files`: preflight and fits follow that selection)
 *   GET    /api/variants       → VariantsResponse  (the conversions the library can make, from core/src/variants.ts: id, label, description, file suffix, and per family the kinds and layers it converts)
 *   GET    /api/models/:id/tensors → TensorsResponse  (scoped, 404 unknown: per safetensors file of the record its metadata and its tensors' names, dtypes and shapes, from the header only; a file that cannot be read now is left out)
 *   POST   /api/models/:id/variants  { recipe } → VariantResponse  (scoped: a converted copy by a core/src/variants.ts recipe: `present` with the copy's record id and links, `converting` with its job and the format it makes (201 when started; one per model and recipe), or `unsupported` with why (also after a failed conversion, until that job is removed); the copy is its own record beside the source, `origin.via: 'convert'`, removed with its source)
 *   POST   /api/models/local   RegisterRequest → { job }  (201: register a LoRA forged in AIStudio, the only way a model enters other than a download: `file` and the example media are paths under `<home>/inbox/` (the forge writes `inbox/forge/`); the job (`type === 'register'`) hashes the file, moves it into `store/<id>/`, copies the media, writes the record (`source: { type: 'local', by: 'aistudio-forge' }`, `origin.via: 'forge'` with its parents by hash) and a card with a "Lineage" section, links the views and emits `models.changed`; its license is the most restrictive of the parents' found in the library and nsfw their OR; the job fails for a file outside the inbox, a kind other than `lora`, or a sha256 already in the library, leaving the file where it was; the new record's id is in `job.modelIds`. With `via: 'merge'` it registers a model merged in AIStudio instead (kind checkpoint, diffusion-model, text-encoder, vae or lora; `parents` are `MergeParent[]`; the weights wait in `inbox/merge/`): `source: { type: 'local', by: 'aistudio-merge' }`, `origin.via: 'merge'` with its parents and recipe, the trigger words, tags, base model, sizes and sampling (of the base parent), the most restrictive license and nsfw of its parents inherited unless the request gives its own, and a card with a "Lineage" and a "Parent cards" section; the job also fails when the weights' own kind contradicts `kind`, and the list form (`ModelSummary.mergedFrom`) names the method and the parents)
 *   POST   /api/downloads      DownloadRequest → Job   (scoped: refuses 409 a version whose family is known and outside the scope; 201; 200 with the pending job when the same download is already queued, running or paused)
 *   POST   /api/ensure         EnsureRequest   → EnsureResponse  (idempotent: make a manifest's models present)
 *   GET    /api/jobs?state=&type=              → Job[]
 *   GET    /api/jobs/:id                       → Job
 *   POST   /api/jobs/:id/(pause|resume|cancel) → Job
 *   DELETE /api/jobs/:id                       → { ok: true }   (finished jobs only)
 *   GET    /api/models?…LibraryQuery           → ModelPage  (scoped: records outside the scope or NSFW-when-not-allowed are hidden)
 *   GET    /api/models/:id                     → ModelView  (scoped: 404 when outside the scope and `all` isn't set; `sizes` and `sampling` are derived per request, see core/src/sizes.ts, core/src/sampling.ts and docs/compatibility.md §8 and §9)
 *   PATCH  /api/models/:id     RecordPatch     → ModelView  (`overrides.nsfw`: true or false is the user's call on NSFW, null returns to the source's flag and the name/tag terms)
 *   DELETE /api/models/:id?files=true          → { ok: true }
 *   GET    /api/models/:id/card                → text/markdown
 *   POST   /api/models/:id/resync               → ModelView  (re-resolve the pinned source and rebuild page/card/description/triggerWords/tags/baseModel/license/creator/stats/nsfw/media; keeps overrides, notes, files, classification, links, origin; a failed resync changes nothing)
 *   POST   /api/models/:id/learn                → Job  (the model assistant reads the model's page and keeps a profile on the record; 201; 409 when the assistant is not configured; `job.type === 'learn'`)
 *   POST   /api/learn[?force=1]                 → Job  (learn every record whose profile is missing, stale, failed or interrupted; `force=1`: every model again; `job.type === 'learn-all'`; 409 when the assistant is not configured)
 *   POST   /api/models/resync                   → Job   (resync every installed record that has a Civitai/Hugging Face source; `job.type === 'resync'`, progress in `job.progress.filesDone`/`filesTotal`/`current`, failures listed in `job.error`)
 *   GET    /api/models/:id/page                 → SourcePage  (the stored whole-page JSON; 404 when the record has none yet — resync fills it)
 *   GET    /api/installed                      → InstalledSources  (installed records by source model/version key, for status badges)
 *   GET    /api/media/:id/:file                → the media file
 *   GET    /api/thumb?url=                     → cached remote image (allowlisted hosts)
 *   POST   /api/verify         { ids?: string[] } → Job
 *   GET    /api/views                          → ViewStatus[]
 *   POST   /api/views/sync                     → ViewSyncResult[]
 *   PUT    /api/views/:view    { mode }         → ViewSyncResult[]  (view: comfyui|llm; mode: symlink|hardlink)
 *   POST   /api/usage          UsageRequest    → UsageResponse  (the model files a host's workflows loaded, by the names ComfyUI's loaders take (`flux1-dev.safetensors`, `loras/x.safetensors`, `illustrious/foo.safetensors`; at most 200, each at most 300 characters; 400 otherwise): stamps as asked for every record with a comfyui link whose name equals one, or whose `folder/name` ends with it, and the source of a converted copy among them; unknown names are ignored; `matched` counts the records stamped; drops the cached storage measurement)
 *   GET    /api/storage?all=&refresh=          → StorageReport  (scoped like /api/models: records the scope hides are not listed but counted in `hidden`, `all=true` lists them; disk use measured on disk, every inode once, so a store file and its hard-linked view entries count once; per model what is its alone, what it shares, what is a copy of it elsewhere (same sha256), when a host last asked for it and who uses it (`WeightroomConfiguration.uses`); leftovers: partial downloads, the inbox, the thumbnail cache, orphans, stray links; the measurement is kept 30 seconds, `refresh=1` walks the disk again, a removal drops it)
 *   POST   /api/storage/plan   RemovalRequest → RemovalPlan  (what removing these models (with their converted copies) and leftovers frees, a blob two models share only when both go; 400 for a leftover Storage does not list or may not remove now, a download's partial among them)
 *   POST   /api/storage/remove RemovalRequest → Job  (201, `job.type === 'remove'`, stage `removing`: `filesDone`/`filesTotal` count the items, `bytesDone` the bytes freed so far, `modelIds` the removed records; models go through the library's own removal, leftovers only when a fresh measurement lists them as removable; 409 naming the models a host pins (`uses[].pinned`) unless `force` is true; emits `models.changed`)
 *   GET    /api/targets                        → Target[]  (scoped: only targets whose accept rules touch an allowed family)
 *   GET    /api/targets/:id/plan               → TargetPlan
 *   GET    /api/comfyui/:folder                → ComfyEntry[]  (what ComfyUI sees in a models folder, with metadata)
 *   GET    /api/ai                             → AiSettings  (the AI providers and the model assistant's settings; a key or sign-in token is never returned: `keySet` and `account.signedIn` say whether one is held)
 *   PUT    /api/ai/assistant   AssistantSettingsInput → AiSettings  (on/off, provider, model and bounds; applies live; 400 for an unknown provider, no model when turning it on, or an invalid bound)
 *   POST   /api/ai/providers   AiProviderInput → AiProvider  (201; `apiKey` is stored in the private `state/ai-secrets.json` and never read back)
 *   PUT    /api/ai/providers/:id  AiProviderPatch → AiProvider  (`apiKey`: a string replaces the key, null removes it, absent keeps it)
 *   DELETE /api/ai/providers/:id               → { ok: true }  (its key and sign-in are erased; the assistant is turned off when it used it)
 *   GET    /api/ai/providers/:id/models        → AiModels  (the provider's own model list, `GET <base>/models`; type an id when it lists none)
 *   POST   /api/ai/providers/:id/test          → AiTestResult  (never an error status: `ok` false with the reason)
 *   POST   /api/ai/providers/:id/signin        → AiProvider  (start the account's device-code sign-in; `account.login` carries the code and link to enter, polled by `GET /api/ai`/`ai.changed`)
 *   DELETE /api/ai/providers/:id/signin        → AiProvider  (cancel a running sign-in, else sign out)
 *   GET    /api/events                         → text/event-stream of ServerEvent
 *
 * Search is per source, in the source's own vocabulary — `SearchQuery` is a union discriminated by
 * `source` (core/src/types.ts):
 *   - `CivitaiSearchQuery` (`source=civitai`): q, types[] (Civitai model types), baseModels[] (Civitai
 *     base model labels), sort, period, checkpointType, username, tag, nsfw, cursor, limit;
 *   - `HfSearchQuery` (`source=hf`): q, author, task (pipeline_tag), library, baseModel + relation
 *     (finetune|adapter|quantized|merge), parameters (a size bucket), license, tags[], sort, nsfw, cursor, limit.
 * Lists repeat their key (`types=LORA&types=LoCon`); `SEARCH_QUERY_FIELDS` in core/src/search.ts is the
 * full table, `searchQueryFromParams` reads it. Hits are `CivitaiSearchHit | HfSearchHit`, each with its
 * source's own facts (`civitai` / `hf`). `cursor` is opaque: pass back `SearchPage.next` unchanged.
 *
 * `ViewLink` (core/src/types.ts) is the contract with workflows: `{ view, folder, name }` is the
 * exact relative placement a ComfyUI/Strata loader reads a model by. `DownloadRequest.link` and
 * `EnsureItem.link` place files there; nothing else renames a model once it has a link.
 *
 * **Host configuration** (`PUT /api/configure`, core/src/configuration.ts): a host app states what
 * it supports in weightroom's own vocabulary (`WeightroomConfiguration`). `scopeOf` (core) builds
 * the resulting `Scope` once and every scoped endpoint above applies it. Every scoped endpoint
 * accepts `all=true` (query param) to bypass the scope (the CLI, and a UI "Show all"). `/api/search`
 * also takes repeated `family=`/`kind=` query parameters in weightroom's own vocabulary (ids from
 * FAMILIES/KINDS) alongside the source's own query shape: they're mapped into that source's terms
 * (Civitai `types`/`baseModels`, the Hub's family tags) and intersected with both the request's own
 * source-specific filters and the configured scope. Configuring emits `configuration.changed` on
 * `/api/events` so open UIs refetch.
 */

export const API_VERSION = 1

export type Health = {
  ok: true
  version: string
  api: number
  home: string
  keys: { hf: boolean; civitai: boolean; modelscope?: boolean }
  /** the model assistant is on and usable (Settings › AI providers); never a key */
  assistant: boolean
  models: number
  jobs: { running: number; queued: number }
}

export type Taxonomy = { kinds: KindInfo[]; families: Family[]; targets: Target[] }

/**
 * `GET /api/search` parameters: the source's own query shape (`SearchQuery`) plus, in weightroom's
 * own vocabulary, repeated `family`/`kind` (ids from FAMILIES/KINDS, mapped per source and
 * intersected with the request's own filters and the configured scope) and `all` (bypass the scope).
 */
export type SearchParams = SearchQuery & { family?: string[]; kind?: Kind[]; all?: boolean }

export type ResolveRequest = {
  ref: string
  /** the files picked (paths of the resolved version); the preview's preflight and fits describe them instead of the source's default selection */
  files?: string[]
}

export type ResolvePreview = {
  resolution: Resolution
  /** per-file: already installed as which record */
  installed: Record<string, string>
  fits: Fit[]
  /** what the main selected file is, from a header preflight (two small range reads) plus the source's evidence */
  classification?: Classification
}

export type DownloadRequest = {
  ref: string
  /** what the job list shows (default: `Download <ref>`), e.g. the model and version name */
  title?: string
  /**
   * file paths to fetch (default: the resolution's selection); an entry ending in `/` means
   * "every file under this repo folder" (expanded against the resolved revision's file list)
   */
  files?: string[]
  /** glob patterns (applied after `files` is expanded) to leave out, e.g. `*​/unet/diffusion_pytorch_model.bin` */
  exclude?: string[]
  /** allow pickle formats (.ckpt/.pt/.bin) for this download */
  allowUnsafe?: boolean
  /** where the model appears in its view, overriding the kind/family default placement */
  link?: ViewLink
  /** keep the selected files together as one folder model (format 'folder', linked as a directory) */
  asFolder?: boolean
  /** verify the installed file's sha256 after download; the job fails with a clear message if it differs */
  sha256?: string
}

/** One model a manifest wants present, by placement rather than by record id. */
export type EnsureItem = {
  /** a Civitai/HF reference; omittable only with `EnsureRequest.dryRun` and `sha256` set (nothing to fetch, just checked) */
  ref?: string
  /** the exact placement a workflow loads it by; `present`/`linked`/`linkable` match against this */
  link: ViewLink
  files?: string[]
  exclude?: string[]
  asFolder?: boolean
  /** verify against this hash; also used to find an already-downloaded file to link instead of fetching again */
  sha256?: string
  allowUnsafe?: boolean
  /** what a queued job is titled (default: `Download <link.name>`) */
  title?: string
}

export type UsageRequest = { names: string[] }
export type UsageResponse = { matched: number }
export type EnsureRequest = { models: EnsureItem[]; /** check only; nothing is linked or queued */ dryRun?: boolean }

export type EnsureItemState = 'present' | 'linked' | 'queued' | 'linkable' | 'missing'

export type EnsureItemResult = { ref?: string; link: ViewLink; state: EnsureItemState; modelId?: string; jobId?: string }

export type EnsureResponse = { items: EnsureItemResult[] }

export type JobsQuery = { state?: JobState[]; type?: JobType }

/** `DELETE /api/jobs?state=…`: the ids of the finished jobs taken off the list. */
export type ClearedJobs = { removed: string[] }

export type ModelsQuery = LibraryQuery

/** `items[].preview` is a relative media URL (`api/media/…`), like `ModelView.media[].url` */
export type ModelPage = { items: ModelSummary[]; total: number; facets: Facets }

/** A record with what the server derives for display. */
export type ModelView = {
  record: ModelRecord
  fits: Fit[]
  /** absolute paths of the files inside the server's filesystem (for hosts on the same machine) */
  paths: string[]
  /** URLs for media and the card are RELATIVE (`api/media/…`): resolve them against the UI page / server base, so they work behind a proxy prefix */
  media: { url: string; role: 'preview' | 'gallery'; kind: 'image' | 'video'; width?: number; height?: number; nsfwLevel: number; meta?: Record<string, unknown> }[]
  cardUrl?: string
  /** Derived per request from the record's override, its stored page (card text, base models) and the core sizes table; `null` when nothing is known. */
  sizes: ModelSizes | null
  /** Derived per request: the record's override, its example images' metadata, the assistant's profile, then the core sampling table; `null` when nothing is known. */
  sampling: ModelSampling | null
  /** LoRAs only: the strength to run at (assistant first, else what its example images used); `null` when unknown. */
  strength?: { recommended: number | null; min: number | null; max: number | null; basis: string } | null
  /** The negative prompt to use (assistant first, else the one most of its example images share); `null` when unknown. */
  negativePrompt?: string | null
  /** What the model assistant learned (stored on the record); `null` until it has. */
  profile: ModelProfile | null
  /** Where learning stands; `state: 'off'` when the assistant is not configured, `null` before the first run. */
  learning: LearningState | null
  /** The effective NSFW flag and why (`override`, `source`, `terms` with the matched term, or `none`); the record's own `nsfw` stays the source's word. */
  nsfw: NsfwVerdict
}

export type ViewStatus = {
  view: 'comfyui' | 'llm'
  /** absolute path of the view directory */
  path: string
  mode: 'symlink' | 'hardlink'
  entries: number
  /** a snippet for ComfyUI's extra_model_paths.yaml pointing at this view */
  comfyExtraModelPaths?: string
}

/** `PUT /api/views/:view` body: switch one view's link mode and resync it. */
export type ViewModeRequest = { mode: 'symlink' | 'hardlink' }

export type ViewSync = ViewSyncResult

/** One model as ComfyUI will list it in a folder (the `name` its loader nodes take). */
export type ComfyEntry = {
  name: string
  modelId: string
  kind: ModelSummary['kind']
  family: string | null
  triggerWords: string[]
  preview?: string
}

/** `connected` opens every (re)connection, before the active jobs: a client that was away refreshes what it may have missed. */
export type ServerEvent =
  | { type: 'connected' }
  | { type: 'job'; job: Job }
  | { type: 'job.removed'; id: string }
  | { type: 'models.changed'; ids: string[] }
  | { type: 'views.changed'; results: ViewSyncResult[] }
  | { type: 'configuration.changed'; configuration: WeightroomConfiguration }
  | { type: 'ai.changed' }

export type ApiError = { error: { code: string; message: string } }

/** `POST /api/models/local`: see `RegisterInput` (core/src/types.ts). */
export type RegisterRequest = RegisterInput

/** `POST /api/models/local` answers with the register job (follow it like a download; `job.modelIds` holds the record once done). */
export type RegisterResponse = { job: Job }

/** `GET /api/models/:id/tensors`: the header of every safetensors file of a record, no weights. `path` is the file's path in the home, `metadata` its `__metadata__`. */
export type TensorsResponse = {
  files: { name: string; path: string; format: string; precision: string | null; metadata: Record<string, string>; tensors: { name: string; dtype: string; shape: number[] }[] }[]
}

/** One conversion the library can make (`GET /api/variants`): the `recipe` id `POST /api/models/:id/variants` takes, and where it applies. */
export type VariantInfo = {
  id: string
  label: string
  description: string
  suffix: string
  families: { family: string; kinds: Kind[]; layers: string[] }[]
}

/** `GET /api/variants`. */
export type VariantsResponse = { variants: VariantInfo[] }

/** A converted copy of a model (`POST /api/models/:id/variants`): made, being made, or not possible and why. */
export type VariantResponse =
  | { state: 'present'; record: { id: string; links: ViewLink[] } }
  | { state: 'converting'; job: Job; /** what the copy is made into (the recipe's label, "INT8 ConvRot") */ format: string }
  | { state: 'unsupported'; reason: string }

export type { RemovalPlan, RemovalPlanItem, RemovalRequest, StorageBucket, StorageLeftover, StorageRecord, StorageReport, StorageUse } from '../../core/src/storage.ts'

export type {
  CacheInfo, CatalogItem, CatalogPage, CatalogQuery, DigestParams, InstalledSources, LearningState, ModelDetail, ModelDigest, ModelProfile, ModelRecord, ModelResearch,
  ModelSampling, ModelSizes, NotesPage, NotesQuery, NotesSummary, OverridesPatch, RecordPatch, ResearchNote, ResearchNoteInput, ResearchRequest, ResearchResults,
  ResearchVerdict, SearchPage, SourceCallOptions, SourcePage, SourceVocabulary, TargetPlan, WeightroomConfiguration,
}

// --- AI providers and the model assistant (docs/design.md §11) ---------------------------------

export type AiKind = 'openai' | 'xai' | 'meta' | 'deepseek' | 'custom'
/** `key`: an API key (or none for a keyless custom server); `account`: the provider's account sign-in (OpenAI ChatGPT, xAI SuperGrok/X). On a provider it is the preferred one; `using` says which is in force. */
export type AiAuth = 'key' | 'account'

export type AiKindInfo = {
  kind: AiKind
  label: string
  /** the provider's own endpoint; `null`: the user gives the base URL (custom) */
  baseUrl: string | null
  /** the kind offers an account sign-in besides a key */
  account: boolean
  /** a key is needed (a custom server may need none) */
  keyRequired: boolean
}

/** One step of a device-code sign-in: show `userCode` and open `verificationUri` on any device. */
export type AiLogin = {
  phase: 'starting' | 'waiting' | 'done' | 'failed' | 'cancelled'
  userCode: string | null
  verificationUri: string | null
  expiresAt: number | null
  message: string | null
  error: string | null
}

export type AiProvider = {
  id: string
  kind: AiKind
  label: string
  enabled: boolean
  baseUrl: string
  /** the preferred credential; the other one is used when only it exists (`using`) */
  auth: AiAuth
  /** a built-in kind (always listed, never added or removed); false for a custom server */
  builtin: boolean
  /** a key or a sign-in exists (a keyless custom server counts once it is added) */
  configured: boolean
  /** the credential in force: the account sign-in first when `auth` prefers it and it exists, else the key; null when neither exists */
  using: AiAuth | null
  /** an API key is held (never the key itself) */
  keySet: boolean
  /** the account sign-in, for a kind that has one */
  account: { signedIn: boolean; email: string | null; expiresAt: number | null; login: AiLogin | null } | null
}

export type AssistantSettings = {
  /** off by default; when off no learn job runs and no provider is called */
  enabled: boolean
  providerId: string | null
  model: string
  bounds: AssistantBounds
  /** on, with an enabled provider, a model and a credential: learn jobs run */
  ready: boolean
  /** why it is not ready although switched on; null otherwise */
  problem: string | null
}

export type AiSettings = { assistant: AssistantSettings; providers: AiProvider[]; kinds: AiKindInfo[] }

export type AssistantSettingsInput = Partial<Pick<AssistantSettings, 'enabled' | 'providerId' | 'model' | 'bounds'>>

/** Built-in kinds exist from the start (`PUT` them); `POST` adds custom servers only. */
export type AiProviderInput = { kind: AiKind; label?: string; baseUrl?: string; apiKey?: string; auth?: AiAuth; enabled?: boolean }
export type AiProviderPatch = { label?: string; baseUrl?: string; apiKey?: string | null; auth?: AiAuth; enabled?: boolean }

/** The models to pick from: the provider's own list, or the Codex catalog for a ChatGPT account (`catalog`: "codex"); a typed id is always allowed. */
export type AiModels = { models: string[]; catalog?: 'codex' }
export type AiTestResult = { ok: boolean; models?: number; error?: string }
