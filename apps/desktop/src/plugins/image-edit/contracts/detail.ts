import type { QwenMove } from '~/lib/image-inference/moves'
import type { RunParameters } from '~/lib/image-inference/loras'
import type { ImageJob } from '~/lib/image-runs/types'
import type { StoredPicture } from '~/lib/pictures/types'
import type { EditSetup, ResizeFit } from './types'

/**
 * Image › Edit › Detail: one main picture worked on in detail with any number of named reference pictures, beside its agent
 * (`image-detail`). Everything Qwen-Image 2.1 edit does runs here: instruction edits that put references onto the main
 * picture, variations, identity-keeping edits, the Qwen moves (`~/lib/image-inference/moves`), enhance, resize.
 *
 * Where a session lives in the workspace (the plugin's `edit/` root, images area):
 *   edit/detail/<session>/session.json                 DetailSession: the main picture's history, the references, the setup
 *   edit/detail/<session>/conversation.json            the Detail agent's conversation
 *   edit/detail/<session>/versions/<version>.png       a version's picture (vision record beside it, src/server/vision)
 *   edit/detail/<session>/references/<reference>.png   a reference's picture (vision record beside it)
 * Session, version and reference ids are time-ordered UUIDs (lib/ids.ts).
 */
export const DETAIL_SESSIONS = 'edit/detail'
export const detailFolder = (sessionId: string) => `${DETAIL_SESSIONS}/${sessionId}/`
export const detailFile = (sessionId: string) => `${DETAIL_SESSIONS}/${sessionId}/session.json`
export const detailConversationFile = (sessionId: string) => `${DETAIL_SESSIONS}/${sessionId}/conversation.json`
export const detailVersionImage = (sessionId: string, versionId: string) => `${DETAIL_SESSIONS}/${sessionId}/versions/${versionId}.png`
export const detailReferenceImage = (sessionId: string, referenceId: string) => `${DETAIL_SESSIONS}/${sessionId}/references/${referenceId}.png`

/** The browser's URLs of a version's or a reference's picture (`thumb`: a thumbnail covering that many pixels). */
export const detailVersionUrl = (sessionId: string, versionId: string, thumb?: number) =>
  `/api/detail/${encodeURIComponent(sessionId)}/versions/${encodeURIComponent(versionId)}${thumb ? `?thumb=${thumb}` : ''}`
export const detailReferenceUrl = (sessionId: string, referenceId: string, thumb?: number) =>
  `/api/detail/${encodeURIComponent(sessionId)}/references/${encodeURIComponent(referenceId)}${thumb ? `?thumb=${thumb}` : ''}`

/** The most references one run takes: the edit workflow's `reference` … `reference_7` (policy `edit.detail.references`). */
export const DETAIL_MAX_REFERENCES = 7

/** Where a picture came from. */
export type DetailOrigin =
  /** from a file dropped, pasted or uploaded before pictures came in only through Image › Import (old sessions only) */
  | { by: 'file'; filename: string }
  /** dragged or picked from any picture source (src/lib/pictures): the picture it was copied from (its metadata came with it) */
  | { by: 'picture'; source: string; ref: string; label: string }
  /** an Image Scratchpad picture (the image-library capability) */
  | { by: 'library'; sessionId: string; imageId: string; label: string }
  /** a version of a Bulk board */
  | { by: 'bulk'; boardId: string; stackId: string; versionId: string }
  /** another plugin's picture sent through `image-detail@1` (Hero Designer, Video): what it said it was */
  | { by: 'plugin'; plugin: string; label: string }
  /** one of this session's own versions made a reference */
  | { by: 'version'; versionId: string }

/** A named picture the instructions can use: `{{name}}` becomes "image N" when a run uses it. */
export type DetailReference = {
  id: string
  /** word-safe and unique in the session (letters, digits, `-`, `_`; 1–32), what `{{name}}` says */
  name: string
  /** what it is, in a few words (the user's or the agent's); the agent reads it */
  note: string
  origin: DetailOrigin
  image: { width: number; height: number; bytes: number }
  addedAt: number
  /** What travels with the picture (src/lib/pictures/types.ts). Old references have none. */
  picture?: StoredPicture
}

export type DetailOperation = 'original' | 'edit' | 'move' | 'enhance' | 'resize' | 'decompose'
export type DetailVersionStatus = 'queued' | 'running' | 'complete' | 'failed' | 'cancelled'

/** What a queued version runs (kept with it, so a restart runs it again from here). Sizes are text as on Bulk ("2048x2048", "2x", "16:9", "same"). */
export type DetailRequest =
  /**
   * an instruction edit of the version it starts from; `{{name}}` in it names references (at most 7 per run); `keepIdentity`
   * runs the consistency workflow (faces and identity held); `size` a new output size (default: the source's shape)
   */
  | { operation: 'edit'; instruction: string; keepIdentity?: boolean; size?: string; seed?: number | null }
  /** a Qwen move; its `from` names a reference */
  | { operation: 'move'; move: QwenMove; seed?: number | null }
  /** a 4x model upscale to `size`, then a light redraw at `strength` (Bulk's enhance), or Kandinsky ImageSR 2.0 */
  | { operation: 'enhance'; size: string; strength: number; prompt?: string; upscaler?: 'photo' | 'art' | 'kandinsky'; seed?: number | null }
  /** scaled or cropped to a size, no model */
  | { operation: 'resize'; size: string; fit: ResizeFit }
  /** Ming-Image 0.2 Design Layer RGBA decomposition into `layers` occlusion-ordered transparent layers */
  | { operation: 'decompose'; layers: number; prompt?: string; seed?: number | null }

export type DetailVersion = {
  id: string
  /** the version it was made from; null for an original */
  parentId: string | null
  operation: DetailOperation
  status: DetailVersionStatus
  /** a few words saying what it is ("Put hat on the man", "Camera: back view"); an original carries its file or picture name */
  label: string
  request: DetailRequest | null
  /** the references it used, as image 2, 3… (by id, with the name they had then) */
  used: { id: string; name: string }[]
  /** versions queued by one request (a count of variations) share it */
  batch: string | null
  by: 'user' | 'agent'
  /** where an original came from (null for made versions) */
  origin: DetailOrigin | null
  workflow: string | null
  parameters: RunParameters
  image: { width: number; height: number; bytes: number } | null
  error: string | null
  createdAt: number
  startedAt: number | null
  finishedAt: number | null
  /** What travels with the picture (src/lib/pictures/types.ts). Old versions have none. */
  picture?: StoredPicture
}

export type DetailSession = {
  schemaVersion: 1
  kind: 'edit-detail'
  id: string
  name: string
  /** what it is for, in the user's words; the agent reads it */
  description: string
  /** the version that is the main picture now (what edits start from by default); null until a picture is set */
  main: string | null
  /** the first picture: never discarded */
  original: string | null
  versions: DetailVersion[]
  references: DetailReference[]
  setup: EditSetup
  createdAt: number
  updatedAt: number
}

/** A session as the sessions page and the tree list it. */
export type DetailSessionSummary = {
  id: string; name: string; description: string
  main: { versionId: string; width: number; height: number } | null
  versions: number; references: number; queued: number
  createdAt: number; updatedAt: number
}

/** What a session's work looks like to the UI: what waits, what runs (with its live run), what failed. */
export type DetailQueueState = { queued: number; running: { versionId: string; job: ImageJob | null }[]; failed: number }

/** A picture to bring in: as the new main picture (a new original when the session has none, else a version from nowhere: `original` operation with no parent) or as a reference. */
export type DetailImport = { png: Uint8Array; name: string; origin: DetailOrigin; role: 'main' | 'reference'; referenceName?: string; note?: string; picture?: StoredPicture }
