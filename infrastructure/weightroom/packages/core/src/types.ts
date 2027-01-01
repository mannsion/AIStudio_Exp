/**
 * weightroom's domain model. Every package codes against these types; the
 * HTTP contract (packages/server/src/contract.ts) and the UI reuse them.
 * Data tables (families, kinds, layouts, signatures, targets) live beside this
 * file; see docs/compatibility.md for the model behind them.
 */

import type { SizePair } from './sizes.ts'
import type { SamplingRecipe } from './sampling.ts'
import type { LearningState, ModelProfile } from './profile.ts'
import type { ModelDigest } from './digest.ts'

// --- What an artifact is ---------------------------------------------------------------------

export type Kind =
  | 'checkpoint'      // full model (UNet/DiT + encoders + VAE)
  | 'diffusion-model' // DiT/UNet only (Qwen-Image, Flux, Wan); ComfyUI `diffusion_models` / `unet`
  | 'lora'            // LoRA and LyCORIS family (variant tells which)
  | 'vae'
  | 'text-encoder'
  | 'clip-vision'
  | 'controlnet'
  | 'embedding'       // textual inversion
  | 'upscaler'
  | 'ipadapter'
  | 'detector'        // ultralytics and similar bounding-box/classifier models
  | 'segmentation'    // SAM and similar (ComfyUI `sams/`; used to share 'detector')
  | 'hypernetwork'
  | 'style-model'     // ComfyUI `style_models` (T2I adapter style models)
  | 'gligen'
  | 'photomaker'
  | 'motion-module'   // AnimateDiff motion modules
  | 'vae-approx'      // TAESD-style fast preview decoders
  | 'face-restore'    // GFPGAN/CodeFormer and similar
  | 'face-analysis'   // insightface embeddings/detection
  | 'background-removal'
  | 'audio-encoder'
  | 'tts'             // text-to-speech voice models (Qwen3-TTS, etc.)
  | 'model-patch'
  | 'latent-upscaler'
  | 'llm'             // GGUF / safetensors language models (Strata)
  | 'llm-projector'   // mmproj
  | 'other'

/** LoRA-family variants, read from tensor names (lora_up/down, hada_, lokr_, dora_scale, …). */
export type LoraVariant = 'lora' | 'locon' | 'loha' | 'lokr' | 'dora' | 'ia3' | 'full-diff' | 'unknown'

/** `diffusers` and `folder` are directory models: a diffusers pipeline (model_index.json), or any other folder a loader reads as a whole (an HF repo snapshot with config.json, a custom node's model folder). */
export type Format = 'safetensors' | 'gguf' | 'diffusers' | 'folder' | 'pickle' | 'onnx' | 'other'

/** Every `Format` value, for validating a host's configured format list. */
export const FORMATS: Format[] = ['safetensors', 'gguf', 'diffusers', 'folder', 'pickle', 'onnx', 'other']

export type Modality = 'image' | 'video' | '3d' | 'text' | 'audio' | 'other'

/** Numeric types of the weights, read from the file (not the name). */
export type Precision = {
  /** Most common dtype by parameter count, normalized: 'bf16', 'fp16', 'fp32', 'fp8-e4m3fn', 'fp8-e5m2', 'int8', 'nf4', 'gguf:Q4_K_M', … */
  dominant: string | null
  /** Share of parameters per dtype, 0..1. */
  shares: Record<string, number>
  mixed: boolean
  /** fp8 with per-tensor scales (ComfyUI "fp8 scaled") */
  scaled?: boolean
  /** e.g. 'gguf:Q4_K_M', 'nf4', 'svdq-int4' */
  quantization?: string
}

export type ClaimAttribute = 'kind' | 'family' | 'format' | 'variant' | 'modality' | 'size'

/** One piece of evidence about an artifact. `from` names the evidence, e.g. 'civitai.baseModel', 'signature:sdxl-lora-kohya', 'path:checkpoints/sdxl/illustrious'. */
export type Claim = { attr: ClaimAttribute; value: string; from: string; weight: number }

export type Classification = {
  kind: Kind
  variant?: LoraVariant
  family: string | null
  format: Format
  modality?: Modality
  precision: Precision | null
  /** 0..1 */
  confidence: number
  claims: Claim[]
  /** Human-readable contradictions between strong claims, e.g. "Civitai says SDXL; the weights look like Flux". */
  conflicts: string[]
}

// --- Taxonomy data ---------------------------------------------------------------------------

export type Family = {
  id: string
  label: string
  parent?: string
  modality: Modality
  aliases: {
    civitaiBaseModel?: string[]
    hfBaseModel?: string[]
    hfTags?: string[]
    ggufArchitecture?: string[]
    /** folder or file-name fragments that point at this family (lowercase), e.g. 'illustrious', 'qwen-2.1' */
    pathHints?: string[]
    /** families whose shorter path hints this family's hints begin with, and which must not be claimed inside them
     * (`minimax_h3_image` begins with H3 video's `minimax_h3`) */
    pathHintsShadow?: string[]
  }
}

export type KindInfo = {
  id: Kind
  label: string
  /** ComfyUI models folder for this kind (`checkpoints`, `loras`, …); null when ComfyUI has none. */
  comfyFolder: string | null
  /** GGUF `general.architecture` values that are this kind whatever the family (llama.cpp writes `clip` into every mmproj). */
  ggufArchitectures?: string[]
  /** File-name prefixes (before `-`, `_` or `.`) that name this kind (`mmproj-…gguf`). */
  filePrefixes?: string[]
}

// --- Where things come from -------------------------------------------------------------------

/** A parsed reference to something remote (see core/references.ts for accepted spellings). */
export type Reference =
  | { source: 'civitai'; modelId?: number; versionId?: number; fileId?: number }
  | { source: 'civitai-hash'; sha256: string }
  | { source: 'hf'; repo: string; revision?: string; path?: string }
  | { source: 'modelscope'; repo: string; revision?: string; path?: string }
  | { source: 'url'; url: string }

/** The pinned origin of an installed record. */
export type SourceRef =
  | { type: 'civitai'; modelId: number; versionId: number; fileIds?: number[]; air?: string }
  | { type: 'hf'; repo: string; commit: string; paths: string[] }
  | { type: 'modelscope'; repo: string; commit: string; paths: string[] }
  | { type: 'url'; url: string }
  /** made on this machine and registered through `LibraryApi.register` (a LoRA forged, or a model merged, in AIStudio); `id` is its own record id, it has no remote to resync from */
  | { type: 'local'; by: 'aistudio-forge' | 'aistudio-merge'; id: string }

export type SourceId = 'civitai' | 'hf' | 'modelscope'

export type License = {
  id?: string
  name?: string
  url?: string
  /** Civitai permissions */
  commercialUse?: string[]
  derivatives?: boolean
  credit?: boolean
  differentLicense?: boolean
}

export type Creator = { name: string; url?: string; avatar?: string }

export type Stats = { downloads?: number; likes?: number; rating?: number; ratingCount?: number; at: string }

// --- Remote catalog (search and detail) -------------------------------------------------------

export type RemoteImage = {
  url: string
  width?: number
  height?: number
  /** Civitai nsfwLevel (1 none … 16+ explicit) or 0 when unknown */
  nsfwLevel: number
  kind: 'image' | 'video'
  /** generation metadata when the source has it (prompt, negativePrompt, sampler, steps, cfgScale, seed, resources, …) */
  meta?: Record<string, unknown>
}

/** What every source's search hit has; each source adds its own facts (`CivitaiSearchHit`, `HfSearchHit`). */
export type SearchHitBase = {
  /** Source id: Civitai model id as string, HF repo id */
  id: string
  name: string
  kind: Kind | null
  family: string | null
  /** raw base model label from the source (Civitai baseModel, HF base_model) */
  baseModel?: string
  creator?: Creator
  tags: string[]
  stats?: Stats
  thumbnail?: RemoteImage
  nsfw: boolean
  updatedAt?: string
  /** latest version id (Civitai) or default revision (HF) */
  latest?: string
  /** what weightroom's research notes say of it, when there are any (`/api/search` and `/api/catalog` add it; never cached) */
  notes?: NotesSummary
  /**
   * the search's words it does not mention: a narrowed Civitai word search lists the models that mention every word
   * first, then, when those are too few, the ones that mention at least half of them, most first (source-civitai
   * `missingWords`)
   */
  missing?: string[]
}

/** What Civitai says about a model, in its own words (cards and the detail show it). */
export type CivitaiModelInfo = {
  /** Civitai's model type ('Checkpoint', 'LORA', 'LoCon', …) */
  type: string
  /** base models across its versions, the latest version's first ('Illustrious', 'SDXL 1.0', …) */
  baseModels: string[]
  /** the latest version is gated: Early Access until a date, or paid-only */
  access?: { kind: 'early' | 'paid'; endsAt?: string }
  /** latest version's name and publication date */
  version?: string
  publishedAt?: string
}

/** How a Hugging Face repo derives from its base model (the Hub's `base_model:<relation>:<repo>` tags). */
export type HfRelation = 'finetune' | 'adapter' | 'quantized' | 'merge'

/** What the Hub says about a repo (cards and the detail show it). */
export type HfModelInfo = {
  /** `pipeline_tag`: 'text-to-image', 'text-generation', … */
  task?: string
  /** `library_name`: 'diffusers', 'transformers', 'gguf', … */
  library?: string
  /** parameter count, from the safetensors index or the GGUF header the Hub read */
  parameters?: number
  /** GGUF quantization types the repo offers ('IQ3_XXS', 'Q4_K_M', 'UD-Q4_K_XL', …), fewest bits first */
  quantizations: string[]
  /** safetensors dtypes that hold the weights, most parameters first ('bf16', 'fp8-e4m3fn', …) */
  dtypes: string[]
  trending?: number
  /** the repo asks for terms to be accepted before downloading */
  gated: boolean
  createdAt?: string
  license?: string
  /** what it derives from: repo ids with how, when the Hub knows */
  baseModels: { repo: string; relation?: HfRelation }[]
  /** GGUF `general.architecture` */
  architecture?: string
}

export type ModelScopeModelInfo = {
  /** primary task (`Tasks[0].Name`), e.g. 'text-to-image' */
  task?: string
  libraries: string[]
  license?: string
  baseModel?: string
  quantizations: string[]
  dtypes: string[]
  gated: boolean
  createdAt?: string
}

export type CivitaiSearchHit = SearchHitBase & { source: 'civitai'; civitai: CivitaiModelInfo }
export type HfSearchHit = SearchHitBase & { source: 'hf'; hf: HfModelInfo }
export type ModelScopeSearchHit = SearchHitBase & { source: 'modelscope'; modelscope: ModelScopeModelInfo }
/** One search result; `source` tells which facts it carries. */
export type SearchHit = CivitaiSearchHit | HfSearchHit | ModelScopeSearchHit

/** Civitai's `sort` values (`GET /api/v1/models`, checked live 2026-10-05). */
export type CivitaiSort = 'Highest Rated' | 'Most Downloaded' | 'Most Liked' | 'Most Discussed' | 'Most Collected' | 'Most Images' | 'Newest' | 'Oldest'
export type CivitaiPeriod = 'Day' | 'Week' | 'Month' | 'Year' | 'AllTime'

/**
 * A Civitai search in Civitai's own vocabulary (`GET /api/v1/models`); `core/src/search.ts`
 * lists the values. Lists match any of their values.
 */
/**
 * The highest content rating a Civitai search shows while NSFW is off, judged by Civitai's own
 * `nsfwLevel` (bits: 1 PG, 2 PG-13, 4 R, 8 X, 16 XXX) rather than the creator's NSFW flag, which
 * many adult models leave off. 'creator' trusts the flag alone.
 */
export type CivitaiSafeRating = 'pg' | 'pg13' | 'r' | 'creator'

export const CIVITAI_SAFE_RATINGS: { id: CivitaiSafeRating; label: string; mask: number | null }[] = [
  { id: 'pg', label: 'PG', mask: 1 },
  { id: 'pg13', label: 'PG-13', mask: 3 },
  { id: 'r', label: 'R', mask: 7 },
  { id: 'creator', label: 'Creator flag only', mask: null },
]

export const DEFAULT_CIVITAI_SAFE_RATING: CivitaiSafeRating = 'pg13'

/**
 * Which content ratings a search or the library shows (`fitsRating` in `rating.ts`): `safe` keeps to the safe rating
 * (NSFW off); the rest only while NSFW is allowed: everything, only adult content (rated R or above, or flagged NSFW by
 * its creator), or one rating exactly, judged by the highest level in Civitai's `nsfwLevel` bits. Sources without
 * levels (the Hub, the library's flag) offer `safe`, `all` and `nsfw` only.
 */
export type ContentRating = 'safe' | 'all' | 'nsfw' | 'r' | 'x' | 'xxx'

export const CONTENT_RATINGS: { id: ContentRating; label: string; levelled: boolean }[] = [
  { id: 'safe', label: 'Safe', levelled: false },
  { id: 'all', label: 'All ratings', levelled: false },
  { id: 'nsfw', label: 'NSFW only', levelled: false },
  { id: 'r', label: 'Rated R', levelled: true },
  { id: 'x', label: 'Rated X', levelled: true },
  { id: 'xxx', label: 'Rated XXX', levelled: true },
]

/** Words that hide a Civitai model (in its name or tags) while NSFW is off: catches what Civitai rates safe but you do not want. */
export const DEFAULT_CIVITAI_HIDDEN_WORDS = ['porn', 'nsfw', 'hentai', 'nude', 'nudity', 'sex', 'xxx', 'lewd']

export type CivitaiSearchQuery = {
  source: 'civitai'
  q?: string
  /** model types ('Checkpoint', 'LORA', 'LoCon', …) */
  types?: string[]
  /** base model labels ('Illustrious', 'SDXL 1.0', 'Flux.1 D', …) */
  baseModels?: string[]
  sort?: CivitaiSort
  period?: CivitaiPeriod
  checkpointType?: 'Trained' | 'Merge'
  /** the creator's user name */
  username?: string
  tag?: string
  nsfw?: boolean
  /** while `nsfw` is on: which ratings to keep (default `all`) */
  rating?: ContentRating
  /** while `nsfw` is off: the highest rating shown (default PG-13) */
  safeRating?: CivitaiSafeRating
  /** while `nsfw` is off: models whose name or tags contain one of these (case-insensitive) are left out */
  hiddenWords?: string[]
  cursor?: string
  limit?: number
}

/** The Hub's `sort` keys (always descending). */
export type HfSort = 'trendingScore' | 'downloads' | 'likes' | 'lastModified' | 'createdAt'

/** A Hugging Face search in the Hub's own vocabulary (`GET /api/models`); `core/src/search.ts` lists the values. */
export type HfSearchQuery = {
  source: 'hf'
  /** matches repo ids */
  q?: string
  /** user or organization */
  author?: string
  /** `pipeline_tag` */
  task?: string
  /** a library tag ('diffusers', 'diffusion-single-file', 'transformers', 'gguf', 'peft', …) */
  library?: string
  /** derived from this repo id … */
  baseModel?: string
  /** … this way (any relation when omitted) */
  relation?: HfRelation
  /** a parameter-size bucket (`HF_PARAMETER_BUCKETS[].id`) */
  parameters?: string
  /** a license id ('apache-2.0', 'mit', …) */
  license?: string
  /** more Hub tags, all required */
  tags?: string[]
  sort?: HfSort
  /** include repos the Hub marks not-for-all-audiences */
  nsfw?: boolean
  /** while `nsfw` is on: `nsfw` keeps only those repos (default `all`) */
  rating?: ContentRating
  cursor?: string
  limit?: number
}

/** ModelScope's `SortBy` keys (`PUT /api/v1/dolphin/models`). */
export type ModelScopeSort = 'Default' | 'DownloadsCount' | 'StarsCount' | 'GmtModified'

/** A ModelScope search in ModelScope's own vocabulary (`PUT /api/v1/dolphin/models`); `core/src/search.ts` lists the values. */
export type ModelScopeSearchQuery = {
  source: 'modelscope'
  q?: string
  task?: string
  library?: string
  license?: string
  tags?: string[]
  sort?: ModelScopeSort
  nsfw?: boolean
  rating?: ContentRating
  cursor?: string
  limit?: number
}

/** One search, in the vocabulary of the source it goes to. */
export type SearchQuery = CivitaiSearchQuery | HfSearchQuery | ModelScopeSearchQuery

/**
 * `next`: the page marker that continues this search (`core/src/search.ts` `pageMarker`); `restarted`: the cursor asked
 * with belonged to another search, so this is this search's first page.
 */
export type SearchPage = { hits: SearchHit[]; next: string | null; total?: number; cache?: CacheInfo; restarted?: boolean }

/**
 * Where a remote answer came from when weightroom's source cache served it (`server/src/source-cache.ts`): when the
 * source gave it, and whether it is an older answer served because the source could not be reached for a fresh one.
 */
export type CacheInfo = {
  /** when the source gave this answer (ISO 8601) */
  at: string
  /** the source failed when a fresh answer was due, so the last stored one is served; `error` is why */
  stale?: boolean
  error?: string
}

/** What a source call may ask of weightroom's source cache: `refresh` asks the source again however fresh the stored answer is. */
export type SourceCallOptions = { refresh?: boolean }

/**
 * A query over every model weightroom's source cache has seen in a search or a page (`GET /api/catalog`): the local
 * catalog of the remote stores, read without asking them. Families include their descendants unless `lineage` is
 * false; `q` matches words in the name, tags, creator and (once its page was read) the description; `content` narrows
 * to SFW or NSFW models.
 */
export type CatalogQuery = {
  source?: SourceId
  family?: string[]
  /** false: `family` matches exactly those families, not their descendants */
  lineage?: boolean
  kind?: Kind[]
  q?: string
  /** every one must be among the model's tags (case-insensitive) */
  tags?: string[]
  content?: 'any' | 'sfw' | 'nsfw'
  /** `match` ranks by how well `q` matches (best first); the rest order by that number, highest or newest first */
  sort?: 'match' | 'downloads' | 'rating' | 'likes' | 'updated' | 'seen'
  /** only models seen within this many hours */
  seenWithinHours?: number
  limit?: number
  offset?: number
}

/** One model of the local catalog: its newest search hit (or one made from its page), when it was last seen, and when its page was last read. */
export type CatalogItem = { hit: SearchHit; seenAt: string; detailAt: string | null; description?: string }

// --- Research (what was concluded about remote models) -----------------------------------------

/** How a model was judged for one purpose. */
export type ResearchVerdict = 'recommended' | 'promising' | 'rejected'

/**
 * What someone (an agent, a person) concluded about one model for one purpose, kept in weightroom (`server/src/research.ts`)
 * for every later look, by any app or agent: its verdict, why, how to prompt it and, for a LoRA, the strength that works.
 * One note per model, author and topic; writing the same topic again replaces it.
 */
export type ResearchNote = {
  id: string
  source: SourceId
  modelId: string
  /** the version it is about, when it is about one */
  versionId: string | null
  /** the model as its page showed it when the note was last written (the notes' family and kind filters read these) */
  modelName: string
  kind: Kind | null
  family: string | null
  nsfw: boolean
  /** who concluded it ("AIStudio model scout", a person's name) */
  author: string
  /** what it was judged for, about the model ("painterly character art on Illustrious") */
  topic: string
  verdict: ResearchVerdict
  /** why, with the evidence */
  text: string
  /** how to prompt it: trigger words, wording, settings */
  prompting: string | null
  /** a LoRA strength that works */
  strength: number | null
  createdAt: string
  updatedAt: string
}

export type ResearchNoteInput = Pick<ResearchNote, 'source' | 'modelId' | 'author' | 'topic' | 'verdict' | 'text'> &
  Partial<Pick<ResearchNote, 'versionId' | 'prompting' | 'strength'>>

/** A model's notes in short: how many, by verdict, and when the newest was written. */
export type NotesSummary = { notes: number; recommended: number; promising: number; rejected: number; updatedAt: string }

/** A search over notes (`GET /api/research/notes`): words in topic, text and prompting; families and kinds of the models noted. */
export type NotesQuery = {
  q?: string
  source?: SourceId
  /** one model's notes */
  model?: string
  verdict?: ResearchVerdict[]
  author?: string
  /** families of the models noted, descendants included unless `lineage` is false */
  family?: string[]
  lineage?: boolean
  kind?: Kind[]
  limit?: number
  offset?: number
}

/**
 * Notes, newest first (best match first with `q`), each with what the local catalog knows of its model now (null once
 * the catalog no longer keeps it).
 */
export type NotesPage = { items: (ResearchNote & { model: CatalogItem | null })[]; total: number; next: number | null }

/** Everything weightroom knows of one remote model at a glance: its page's digest and every note about it, newest first. */
export type ModelResearch = { digest: ModelDigest; notes: ResearchNote[] }

/** How a digest is made: example themes kept, description characters kept, and terms that say nothing about a model. */
export type DigestParams = { terms?: number; descriptionChars?: number; exclude?: string[] }

/** Many models' research at once (`POST /api/research/digests`), each read through the source cache. */
export type ResearchRequest = DigestParams & { models: { source: SourceId; id: string }[]; refresh?: boolean }

/** Each asked model's research, in the order asked, or why it could not be read (unknown, outside the scope, the source failed). */
export type ResearchResults = { items: ({ source: SourceId; id: string } & ({ research: ModelResearch } | { error: string }))[] }

export type CatalogPage = { items: CatalogItem[]; total: number; next: number | null }

/** A value a source can be searched by, with how to show it. */
export type VocabularyEntry = { id: string; label: string; group?: string }

/**
 * What a source can be searched by, read from the source where it publishes it (Civitai's enums,
 * the Hub's tag lists) and falling back to `core/src/search.ts` when it can't be reached.
 */
export type SourceVocabulary =
  | { source: 'civitai'; types: string[]; baseModels: string[] }
  | { source: 'hf'; tasks: VocabularyEntry[]; libraries: VocabularyEntry[]; licenses: VocabularyEntry[] }
  | { source: 'modelscope'; tasks: VocabularyEntry[]; libraries: VocabularyEntry[]; licenses: VocabularyEntry[] }

/** One file a source offers for a version/revision. */
export type RemoteFile = {
  /** path inside the repo (HF) or the file name (Civitai) */
  path: string
  name: string
  size: number | null
  sha256: string | null
  /** git blob SHA-1 (HF non-LFS files) */
  gitOid?: string
  xetHash?: string
  format: Format
  /** source-reported precision label ('fp16', 'fp8', …) — a hint until the header is read */
  precisionHint?: string
  /** Civitai: 'pruned' | 'full'; primary file flag; scan results */
  sizeTag?: string
  primary?: boolean
  pickleScan?: string
  virusScan?: string
  /** Civitai file id */
  fileId?: number
  /** Download URL (may redirect to signed storage). */
  url: string
}

/**
 * One way to download a model that a repo offers — a GGUF quant (all its split parts), a sharded
 * checkpoint (index, shards and the configs next to them), a diffusers pipeline, one single file —
 * found from the repo's structure, never from model names.
 */
export type FileVariant = {
  /** stable within the version: 'gguf:<dir/stem>', 'sharded:<index>', 'diffusers:<dir>', 'file:<path>' */
  id: string
  /** 'Q4_K_M', 'model · 4 shards', 'Diffusers pipeline', a file name */
  label: string
  /** what it is a variant of, for showing them together: a GGUF stem, a folder, 'Diffusers' */
  group: string
  /** projectors (mmproj) go with a model; weights are the model */
  role: 'weights' | 'projector'
  layout: 'single' | 'sharded' | 'split' | 'diffusers' | 'folder'
  format: Format
  /** GGUF quant type or precision from the names ('Q4_K_M', 'UD-IQ1_M', 'bf16', 'fp8') — a hint until a header is read */
  quantization?: string
  /** every path it needs */
  files: string[]
  /** total bytes; null when a size is unknown */
  size: number | null
  /** the source's default pick */
  recommended?: boolean
}

export type ModelVersion = {
  id: string
  name: string
  baseModel?: string
  family: string | null
  kind: Kind | null
  publishedAt?: string
  triggerWords: string[]
  files: RemoteFile[]
  /** the downloadable shapes among `files` (Hugging Face repos); files outside every variant are configs, docs and images */
  variants?: FileVariant[]
  images: RemoteImage[]
  description?: string
  earlyAccess?: boolean
}

export type ModelDetail = {
  source: SourceId
  id: string
  name: string
  kind: Kind | null
  family: string | null
  creator?: Creator
  tags: string[]
  description?: string
  license?: License
  nsfw: boolean
  stats?: Stats
  versions: ModelVersion[]
  /**
   * The full readable page: the model description, then every version's notes (the requested or
   * newest version first, marked), then a Details block (base model, trigger words, usage
   * settings). Built by the same function that writes an installed record's card (`cards/<id>.md`)
   * — Civitai and Hugging Face alike — so an agent reading a live detail sees what an installed
   * model's card would hold.
   */
  card?: string
  url: string
  /** the source's own facts, as on its search hits */
  civitai?: CivitaiModelInfo
  hf?: HfModelInfo
  modelscope?: ModelScopeModelInfo
  /** the installed/requested version's gallery images with generation meta, when cheap to fetch alongside the detail */
  gallery?: RemoteImage[]
  /** set when weightroom's source cache answered */
  cache?: CacheInfo
}

/**
 * The whole source page kept for a record, resyncable: the source's own API JSON for the model
 * (every version included; Civitai: `{ model, version }`, the model JSON and the installed version's own
 * detail JSON), its README when the source has one (Hugging Face), and the installed
 * version's gallery with each image's generation meta. Stored at `pages/<id>.json`
 * (`ModelRecord.page`); nothing from the source response is dropped. `raw`/`readme` are the
 * source's own JSON/text, kept opaque here — `source` says which source wrote them.
 */
export type SourcePage = {
  schema: 1
  source: SourceId
  fetchedAt: string
  url: string
  raw: unknown
  readme?: string
  gallery: RemoteImage[]
}

/**
 * A reference resolved to one immutable version/revision and the files to fetch,
 * with everything needed to write the record afterwards.
 */
export type Resolution = {
  source: SourceRef
  name: string
  version?: string
  kind: Kind | null
  family: string | null
  files: RemoteFile[]
  /** files selected by default (paths) */
  selected: string[]
  meta: {
    description?: string
    /** markdown model card (HF README, or Civitai description converted) */
    card?: string
    triggerWords: string[]
    tags: string[]
    baseModel?: string
    license?: License
    creator?: Creator
    stats?: Stats
    nsfw: boolean
    images: RemoteImage[]
    url: string
  }
  /** classification evidence the source itself provides */
  claims: Claim[]
}

// --- The library ------------------------------------------------------------------------------

export type RecordFile = {
  /** path relative to the weightroom home, e.g. 'store/01J…/foo.safetensors' (or a directory for diffusers) */
  path: string
  name: string
  size: number
  sha256: string | null
  role: 'model' | 'config' | 'tokenizer' | 'other'
  format: Format
  /** the source path (HF repo path, Civitai file name) */
  remotePath?: string
}

/**
 * One source of a forged LoRA, kept by hash since its record can be deleted later. `components` is what was taken from it
 * (per module, as the forge wrote it); weightroom keeps it as it came.
 */
export type ForgeParent = {
  sha256: string
  /** its record id in this library, when it had one */
  record?: string
  /** its pinned reference (`referenceOf`), when it had one */
  ref?: string
  name: string
  version?: string
  strength: number
  components: unknown
}

/**
 * One source of a model merged in AIStudio, kept by hash since its record can be deleted later. `role` says what it fed
 * (`base` the model the others were measured against, `model` another merged model, `lora` a baked or merged LoRA,
 * `text-encoder` / `vae` a swapped component); `weight` is its share and `detail` what was taken from it, as the merge
 * wrote it. Weightroom keeps both as they came.
 */
export type MergeParent = {
  sha256: string
  record?: string
  ref?: string
  name: string
  version?: string
  role: 'base' | 'model' | 'lora' | 'text-encoder' | 'vae'
  kind?: Kind
  family?: string
  weight?: number
  detail?: unknown
}

/** An example image or video of a registered model: a file under `<home>/inbox/`, with Civitai-style generation meta (prompt, negativePrompt, seed, steps, cfgScale, sampler, resources). */
export type RegisterMedia = { path: string; meta?: Record<string, unknown>; nsfwLevel?: number }

/**
 * What `LibraryApi.register` takes (`POST /api/models/local`): a LoRA forged in AIStudio (`via` absent or `forge`; kind `lora`),
 * or a model merged in AIStudio (`via: 'merge'`; kind checkpoint, diffusion-model, text-encoder, vae or lora), waiting in the inbox.
 */
export type RegisterInput = {
  /** the weights, relative to `<home>/inbox/` (e.g. `forge/knight-eyes.safetensors`); anything outside the inbox is refused */
  file: string
  /** forge: only `lora`; merge: `checkpoint`, `diffusion-model`, `text-encoder`, `vae` or `lora`, and the weights must look like it */
  kind?: Kind
  /** how it was made; absent means `forge` */
  via?: 'forge' | 'merge'
  name: string
  version?: string
  /** short description (shown in lists) */
  description?: string
  /** the card text (markdown); the lineage section is added to it */
  card?: string
  family: string
  baseModel?: string
  triggerWords?: string[]
  tags?: string[]
  nsfw?: boolean
  /** merged with the parents' licenses found in the library: the most restrictive wins */
  license?: License
  /** forge: `ForgeParent[]`; merge: `MergeParent[]` */
  parents: ForgeParent[] | MergeParent[]
  recipe?: Record<string, unknown>
  /**
   * merge only: the base parent's effective sizes and sampling (what its page shows), which the caller read from it;
   * they become the merge's overrides when it has none of its own. Without them the base parent's own overrides are inherited.
   */
  inherited?: { sizes?: { native: [number, number]; sizes?: [number, number][] }; sampling?: SamplingRecipe }
  /** examples, relative to `<home>/inbox/`; the first is the preview */
  media?: RegisterMedia[]
}

export type MediaItem = {
  /** path relative to the weightroom home ('media/<id>/0.webp') */
  path: string
  role: 'preview' | 'gallery'
  kind: 'image' | 'video'
  width?: number
  height?: number
  nsfwLevel: number
  meta?: Record<string, unknown>
  sourceUrl?: string
}

/** Where a record appears in a consumer view (ComfyUI: folder + the name its loaders use). */
export type ViewLink = { view: 'comfyui' | 'llm'; folder: string; name: string }

export type ModelRecord = {
  schema: 1
  id: string
  name: string
  version?: string
  source: SourceRef
  files: RecordFile[]
  classification: Classification
  overrides: { kind?: Kind; family?: string; variant?: LoraVariant; sizes?: { native: SizePair; sizes?: SizePair[] }; sampling?: SamplingRecipe; /** the user's own call on NSFW; wins over the source's flag and the name/tag terms */ nsfw?: boolean }
  triggerWords: string[]
  tags: string[]
  description?: string
  /** path relative to home ('cards/<id>.md') */
  card?: string
  /** path relative to home ('pages/<id>.json'), the whole source page (SourcePage) */
  page?: string
  /** base model as the source writes it (e.g. "Illustrious", "Flux.1 D"); not inferred, just kept */
  baseModel?: string
  media: MediaItem[]
  license?: License
  creator?: Creator
  stats?: Stats
  nsfw: boolean
  links: ViewLink[]
  url?: string
  notes?: string
  /**
   * how it entered the library: downloaded (or adopted from a local folder), or converted from another record of the
   * library (`from`, by the `variants.json` recipe `recipe`): a cache of its source, deleted with it
   */
  origin:
    | { via: 'download'; at: string; from?: string; mode?: 'link' | 'move' | 'copy' }
    | { via: 'convert'; at: string; from: string; recipe: string }
    | { via: 'forge'; at: string; parents: ForgeParent[]; recipe: Record<string, unknown> }
    | { via: 'merge'; at: string; parents: MergeParent[]; recipe: Record<string, unknown> }
  createdAt: string
  updatedAt: string
  verifiedAt?: string
  /** what the model assistant learned from the model's page (docs/compatibility.md §9); absent until it has learned */
  profile?: ModelProfile
  /** where learning stands; written by the library's learn job */
  learning?: LearningState
  /**
   * The prediction type the checkpoint was trained with, read from its safetensors header at install or scan (plan Part C §2):
   * 'v' when the header has the `v_pred` key, 'eps' otherwise. Absent when no header was read (GGUF, diffusers, not yet scanned)
   */
  prediction?: 'v' | 'eps'
  /** the header carries `ztsnr` beside `v_pred`: zero-terminal SNR (ComfyUI sets it only in the v-prediction branch) */
  zsnr?: boolean
  /** the header carries the `v_pred` key; false when it was read and lacks it, so a model Weightroom marked v-pred by name needs the explicit switch */
  predictionKeys?: boolean
}

/** The list form of a record (search results, tables). */
export type ModelSummary = Pick<ModelRecord, 'id' | 'name' | 'version' | 'tags' | 'nsfw' | 'triggerWords' | 'links' | 'createdAt' | 'updatedAt'> & {
  kind: Kind
  variant?: LoraVariant
  family: string | null
  format: Format
  precision: string | null
  /** the prediction type and keys of the header (`ModelRecord.prediction`, `zsnr`, `predictionKeys`), when it was read */
  prediction?: 'v' | 'eps'
  zsnr?: boolean
  predictionKeys?: boolean
  size: number
  source: SourceRef['type']
  /** the pinned reference it was downloaded from (`civitai:<model>@<version>`, `hf:<repo>@<commit>`, or the URL); `keysOfRef` gives its identity keys */
  sourceRef: string
  preview?: string
  confidence: number
  /** a converted copy of another record (`ModelRecord.origin.via === 'convert'`): which, and by which recipe */
  derivedFrom?: { record: string; recipe: string }
  /** a model merged in AIStudio (`origin.via === 'merge'`): the method and its parents (by record when they are still in the library) */
  mergedFrom?: { method: string; parents: { record?: string; name: string; role: string }[] }
  /** a LoRA's recommended strength (`loraStrengthFor`: the model assistant, else its examples), when known */
  strength?: { recommended: number | null; min: number | null; max: number | null; basis: string } | null
  /** the negative prompt its author recommends (`negativePromptFor`), when known */
  negativePrompt?: string | null
  /** the steps its own example images or the model assistant's recipe use, when known (the full recipe is the model view's `sampling`) */
  recipeSteps?: number | null
  /** the model assistant's warnings from its page, verbatim */
  warnings?: string[]
}

// --- Consumers ---------------------------------------------------------------------------------

export type FamilyMatch = { is: string } | { within: string }

export type TargetRule = {
  id: string
  kind: Kind | Kind[]
  family: FamilyMatch
  formats?: Format[]
  precision?: { allow?: string[]; deny?: string[] }
  fit?: 'native' | 'compatible'
  note?: string
  role?: string
}

export type Target = {
  id: string
  label: string
  view: ViewLink['view']
  accepts: TargetRule[]
  /** roles the target needs to run at all (rule ids that must each have an installed match) */
  requires?: { role: string; rule: string }[]
  /** roles worth having but not needed to run (shown in the plan, never block `ready`) */
  recommends?: { role: string; rule: string; note?: string }[]
}

export type FitLevel = 'native' | 'compatible' | 'incompatible'

export type Fit = { target: string; level: FitLevel; rule?: string; reason: string }

export type TargetPlan = {
  target: string
  roles: { role: string; rule: string; required: boolean; note?: string; installed: { id: string; name: string }[] }[]
  ready: boolean
}

// --- Work in progress ------------------------------------------------------------------------

export type JobType = 'download' | 'verify' | 'views' | 'resync' | 'learn' | 'learn-all' | 'convert' | 'register' | 'remove'
export type JobState = 'queued' | 'running' | 'paused' | 'done' | 'failed' | 'cancelled'
export type JobStage = 'queued' | 'resolving' | 'preflight' | 'hashing' | 'downloading' | 'converting' | 'verifying' | 'publishing' | 'linking' | 'removing' | 'done'

export type JobProgress = {
  stage: JobStage
  /** logical bytes done / total for the job */
  bytesDone: number
  bytesTotal: number | null
  filesDone: number
  filesTotal: number | null
  /** bytes per second, smoothed */
  speed: number
  /** seconds left, when known */
  eta: number | null
  /** what it is working on right now (file name, model name) */
  current?: string
  message?: string
  /** Why a running job receives nothing now (a rate limit, a timeout) and when it retries (ISO time); null once data flows again. */
  wait?: { reason: string; until: string | null } | null
}

export type Job = {
  id: string
  type: JobType
  state: JobState
  title: string
  params: Record<string, unknown>
  progress: JobProgress
  error?: string
  /** records created or touched */
  modelIds: string[]
  createdAt: string
  startedAt?: string
  finishedAt?: string
}
