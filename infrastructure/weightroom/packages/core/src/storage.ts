import type { Kind, ViewLink } from './types.ts'

/**
 * Disk use of a weightroom home and what removing things from it frees (`GET /api/storage`,
 * `POST /api/storage/plan`, `POST /api/storage/remove`). Every byte count is measured on disk: a
 * file's allocated blocks (`blocks * 512`, what `du` counts), and a file held by several hard links
 * (a store file and its view links, or two records sharing one blob) is counted once.
 */

/** Who uses a model, as the host told weightroom (`WeightroomConfiguration.uses`). */
export type StorageUse = {
  /** plain words, e.g. "AIStudio · image stage" */
  by: string
  /** the host needs it to run (a pinned manifest stage): removal is refused unless forced */
  pinned: boolean
}

/** A use the host declares in its configuration, matched to a record by a file's sha256 or by its view placement. */
export type HostUse = StorageUse & { sha256?: string; link?: ViewLink }

export type StorageRecord = {
  id: string
  name: string
  version: string | null
  kind: Kind
  family: string | null
  /** the family's label for display (core/src/families.ts), or null */
  familyLabel: string | null
  /** 'civitai' | 'hf' | 'local' */
  source: string
  /** how it came to be: download, convert (a converted copy), forge (a LoRA forged in AIStudio), merge */
  origin: 'download' | 'convert' | 'forge' | 'merge'
  /** the source reference as text (`civitai:123@456`, `hf:org/repo`), or null */
  sourceRef: string | null
  createdAt: string
  /** when a host last asked weightroom for this model (`/api/ensure` answered with it); null: not since tracking began */
  lastAskedAt: string | null
  /** bytes on disk that belong to this record alone: removing it (with its copies) frees at least this */
  bytes: number
  /** bytes on disk of files this record shares with other records (the same blob, hard-linked): freed only when every sharer goes */
  sharedBytes: number
  /** the records it shares blobs with */
  sharedWith: string[]
  /** records whose files have the same sha256 but are separate copies on disk (space a dedupe could win back) */
  duplicateOf: string[]
  /** its card, page and media on disk (also freed by a removal) */
  extraBytes: number
  /** its view placements: the paths ComfyUI or an LLM server loads it by (`comfyui/loras/x.safetensors`) */
  links: ViewLink[]
  /** who uses it (from the host's configuration); empty: nothing the host told weightroom about */
  uses: StorageUse[]
  /** its converted copies: they are removed with it */
  copies: string[]
  /** for a converted copy: the record it was made from */
  copyOf: string | null
  /** for a converted copy: its recipe (`int8-convrot`) and the recipe's label from variants.json; a cache of its source, made again when needed */
  variant: { recipe: string; label: string } | null
  /** for a merge or a forged LoRA: what it was made from, in recipe order (`id`: the parent's record here, null when it is not in the library) */
  parents: { id: string | null; name: string; role: string }[]
  /** records made from this one: merges and forged LoRAs that name it as a parent (converted copies are in `copies`) */
  children: string[]
  /** the host's configuration takes this kind and family (an engine of the host can load it); true when the host set no rules */
  hostWants: boolean
  /** the ComfyUI folder its first comfyui link sits in (`loras`, `ultralytics`), to tell apart what `kind` lumps as other; null when it has none */
  folder: string | null
  /** a file of the record is not on disk (a drive not mounted, deleted by hand) */
  missingFiles: number
}

export type StorageBucket = { id: string | null; label: string; bytes: number; count: number }

/** Something weightroom left behind that no model needs; `path` is relative to the home and is what `remove` takes. */
export type StorageLeftover = {
  kind: 'transfer' | 'inbox' | 'cache' | 'orphan' | 'broken-link'
  path: string
  bytes: number
  modifiedAt: string | null
  /** plain words: what it is and why it can (or cannot) go */
  note: string
  /** false: something still needs it (a paused or running download's partial); shown, not removable */
  removable: boolean
}

export type StorageReport = {
  measuredAt: string
  /** when weightroom began recording which models hosts ask for (and run); `lastAskedAt` knows nothing before it; null: not recorded */
  usageSince: string | null
  durationMs: number
  home: string
  /** the disk the home is on; null when it could not be read */
  disk: { total: number; free: number } | null
  totals: {
    /** the whole home on disk, every inode once */
    home: number
    /** model files (store) */
    models: number
    /** cards, pages, media, index and state */
    metadata: number
    /** everything in `leftovers` */
    leftovers: number
  }
  byKind: StorageBucket[]
  byFamily: StorageBucket[]
  bySource: StorageBucket[]
  records: StorageRecord[]
  /** records the content scope hides (`all=true` shows them): counted in the totals, not listed */
  hidden: { count: number; bytes: number }
  leftovers: StorageLeftover[]
}

export type RemovalPlanItem = {
  id: string
  name: string
  version: string | null
  /** converted copies removed with it */
  copies: { id: string; name: string }[]
  /** bytes this item frees given the whole selection (shared blobs freed only when all sharers are selected) */
  frees: number
  /** shared bytes that stay because a record not selected still uses them */
  keeps: number
  uses: StorageUse[]
  pinned: boolean
  links: ViewLink[]
}

export type RemovalPlan = {
  items: RemovalPlanItem[]
  leftovers: StorageLeftover[]
  /** total bytes freed by the whole selection */
  frees: number
  /** ids the host pins: refused unless `force` */
  pinned: string[]
  /** ids that are not in the library (already gone) */
  unknown: string[]
}

export type RemovalRequest = {
  /** record ids */
  ids?: string[]
  /** home-relative leftover paths (from `StorageReport.leftovers`) */
  leftovers?: string[]
  /** remove pinned models too (the UI asks again, by name, before sending it) */
  force?: boolean
}
