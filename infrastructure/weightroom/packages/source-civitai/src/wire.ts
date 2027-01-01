/**
 * Shapes of Civitai's own JSON, trimmed to the fields we read. Recorded from the live public API
 * (see tests/fixtures) — not Civitai's full documented schema, just what we use.
 */

export type CivitaiHashes = {
  SHA256?: string
  AutoV2?: string
  CRC32?: string
  BLAKE3?: string
}

export type CivitaiFileMetadata = {
  format?: string // 'SafeTensor' | 'PickleTensor' | 'Other'
  size?: string // 'full' | 'pruned'
  fp?: string // 'fp16' | 'fp32' | 'bf16' | ...
}

export type CivitaiFile = {
  id: number
  sizeKB?: number
  name: string
  type?: string // 'Model' | 'VAE' | 'Config' | 'Archive' | 'Training Data' | ...
  pickleScanResult?: string
  virusScanResult?: string
  metadata?: CivitaiFileMetadata
  hashes?: CivitaiHashes
  downloadUrl: string
  primary?: boolean
}

export type CivitaiImageMeta = Record<string, unknown>

export type CivitaiImage = {
  url: string
  nsfwLevel?: number
  width?: number
  height?: number
  type?: string // 'image' | 'video'
  meta?: CivitaiImageMeta | null
}

export type CivitaiCreator = { username?: string; image?: string | null }

export type CivitaiStats = {
  downloadCount?: number
  thumbsUpCount?: number
  thumbsDownCount?: number
  commentCount?: number
  rating?: number
  ratingCount?: number
}

/**
 * A version embedded in a model listing. Confirmed live (2026-10-05) that the two endpoints that
 * embed versions disagree on richness: `GET /models?...` (search) includes `trainedWords` and
 * `description` per version; `GET /models/{id}` (single model detail) does not (nor `air`) —
 * `toModelVersionFromSummary` uses them when present and falls back to empty/undefined otherwise.
 */
export type CivitaiModelVersionSummary = {
  id: number
  name: string
  baseModel?: string
  baseModelType?: string
  createdAt?: string
  publishedAt?: string
  availability?: string // 'Public' | 'EarlyAccess' | 'Private'
  /** gated versions: Early Access until `endsAt`, or paid-only when `permanent` (recorded 2026-10-05) */
  paidAccess?: { permanent?: boolean; endsAt?: string | null } | null
  nsfwLevel?: number
  stats?: CivitaiStats
  files: CivitaiFile[]
  images?: CivitaiImage[]
  downloadUrl?: string
  trainedWords?: string[]
  description?: string | null
  /** usage hints Civitai sometimes publishes per version (clipSkip, steps, cfgScale, strength, …); kept as-is, never hardcoded field by field. */
  clipSkip?: number
  settings?: Record<string, unknown>
}

/** The richer shape from `GET /model-versions/{id}` and `GET /model-versions/by-hash/{sha256}`. */
export type CivitaiModelVersionDetail = CivitaiModelVersionSummary & {
  modelId: number
  trainedWords?: string[]
  description?: string | null
  air?: string
  model?: { name: string; type: string; nsfw: boolean; poi?: boolean }
}

export type CivitaiModel = {
  id: number
  name: string
  description?: string | null
  type: string // 'Checkpoint' | 'LORA' | 'TextualInversion' | ...
  nsfw?: boolean
  nsfwLevel?: number
  allowNoCredit?: boolean
  allowCommercialUse?: string[]
  allowDerivatives?: boolean
  allowDifferentLicense?: boolean
  creator?: CivitaiCreator
  tags?: string[]
  stats?: CivitaiStats
  /** base models across the versions (search listings) */
  baseModels?: string[]
  modelVersions: CivitaiModelVersionSummary[]
}

/** `GET /api/v1/enums`, the lists we read. */
export type CivitaiEnums = { ModelType?: string[]; BaseModel?: string[] }

export type CivitaiModelsPage = {
  items: CivitaiModel[]
  metadata?: { totalItems?: number; nextCursor?: string | null; nextPage?: string | null }
}

/** `GET /api/v1/images?modelVersionId=…`: a page of a version's gallery, each with its generation meta. */
/**
 * One image of `GET /api/v1/images`: generation data only with `withMeta=true`; `nsfwLevel` is a
 * word there ('None', 'Soft', 'Mature', 'X') and the numeric level (the same flags as a version
 * image's `nsfwLevel`) is `browsingLevel`.
 */
export type CivitaiGalleryImage = Omit<CivitaiImage, 'nsfwLevel'> & { nsfwLevel?: string | number | null; browsingLevel?: number }

export type CivitaiImagesPage = {
  items: CivitaiGalleryImage[]
  metadata?: { nextCursor?: string | null; nextPage?: string | null }
}
