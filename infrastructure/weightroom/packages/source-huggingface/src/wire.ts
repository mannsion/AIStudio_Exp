/**
 * Shapes of Hugging Face's own JSON, trimmed to the fields we read. Recorded from the live public
 * Hub API (see tests/fixtures) — not the Hub's full documented schema, just what we use.
 */

/** `size` and `lfs` are present when the model was fetched with `blobs=true` */
export type HfSibling = { rfilename: string; size?: number; lfs?: { sha256: string; size: number } }

export type HfCardData = {
  base_model?: string | string[]
  base_model_relation?: string
  license?: string
  tags?: string[]
  pipeline_tag?: string
  library_name?: string
  instance_prompt?: string
  /** the card's example outputs (`output.url` may be relative to the repo) */
  widget?: { text?: string; output?: { url?: string } }[]
  [key: string]: unknown
}

export type HfModel = {
  id: string // 'org/repo' (or 'repo' for no-org models)
  author?: string
  sha?: string // the default revision's commit
  lastModified?: string
  createdAt?: string
  likes?: number
  downloads?: number
  private?: boolean
  gated?: boolean | string
  pipeline_tag?: string
  library_name?: string
  tags?: string[]
  cardData?: HfCardData
  siblings?: HfSibling[]
  trendingScore?: number
  /** what the Hub read from the GGUF header (`expand[]=gguf`) */
  gguf?: { total?: number; architecture?: string; context_length?: number }
  /** parameters per dtype from the safetensors headers (`expand[]=safetensors`) */
  safetensors?: { parameters?: Record<string, number>; total?: number }
}

/** `GET /api/models-tags-by-type`: the Hub's own tag lists (the ones we read). */
export type HfTagsByType = {
  pipeline_tag?: { id: string; label: string; subType?: string }[]
  library?: { id: string; label: string }[]
  license?: { id: string; label: string }[]
}

export type HfRevision = { sha: string }

export type HfTreeEntry = {
  type: 'file' | 'directory'
  oid: string
  size?: number
  path: string
  lfs?: { oid: string; size: number; pointerSize?: number }
  xetHash?: string
}
