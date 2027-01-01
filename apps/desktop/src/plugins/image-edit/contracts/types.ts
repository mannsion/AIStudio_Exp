import type { ImageAgentUse } from '~/lib/image-inference/config'
import type { ImageControl } from '~/lib/image-inference/control'
import type { LoraStep, RunParameters } from '~/lib/image-inference/loras'
import type { ImageJob } from '~/lib/image-runs/types'
import type { StoredPicture } from '~/lib/pictures/types'

/**
 * Image Edit: pictures brought in from other places (dragged or picked from imports and galleries) and everything done to them.
 * Work happens on boards; a board is a gallery of stacks plus a conversation with the edit agent. A stack is one picture
 * and its whole history: its original and every version made from it (edits, fills, resizes, enhancements), each kept
 * until it is thrown out. The gallery shows each stack as one square (its pick); opening it shows all of its versions.
 * Only Qwen-Image 2.1 edits for now (engine `qwen-image`, its edit workflow and its LoRAs); resizing needs no model and
 * enhancing upscales with a model upscaler, then lets Qwen-Image redraw fine detail lightly.
 *
 * Enhancements are kept apart from the history as improved versions: higher-resolution outputs of the picture that are
 * never edited themselves, and that go when the picture is edited again (they would no longer match it). An enhancement
 * that becomes the original instead (`then` original or replace) is the picture from then on, editable like any version.
 */

/** A board's own image setup: the Qwen-Image 2.1 model its edits run on ('' the engine's default) and its LoRA tree. */
/** A board's or a Detail session's own setup: its model (empty inherits) and LoRA tree, and the agent fields it sets (domain/edit-setup.ts). */
export type EditSetup = { model: string; loras: LoraStep[]; loraStrengthFollows?: boolean; agent?: ImageAgentUse }

export type EditBoard = {
  schemaVersion: 1
  kind: 'edit-board'
  id: string
  name: string
  /** What the board is for, in the user's words; the agent reads it. */
  description: string
  setup: EditSetup
  createdAt: number
  updatedAt: number
}

/** Where a stack's first picture came from. */
export type EditOrigin =
  /** from a file dropped or pasted before pictures came in only through Image › Import (old stacks only): the file's name */
  | { by: 'file'; filename: string }
  /** dragged or picked from any picture source (src/lib/pictures): the picture it was copied from (its metadata came with it) */
  | { by: 'picture'; source: string; ref: string; label: string }
  /** dragged or picked from another gallery (the image-library capability): where it was */
  | { by: 'library'; sessionId: string; imageId: string; label: string }
  /** split out of another stack of this board */
  | { by: 'split'; stackId: string; versionId: string }

/** What a version is: the picture brought in, or what was done to its parent. */
export type EditOperation = 'original' | 'edit' | 'fill' | 'resize' | 'enhance'
export type EditVersionStatus = 'queued' | 'running' | 'complete' | 'failed' | 'cancelled'

/** How a picture takes a target box of another shape: inside it keeping its shape, cropped to fill it, or stretched to it. */
export type ResizeFit = 'contain' | 'crop' | 'stretch'

/** How an edit takes a new shape (the shared edit planner's EditFit): the engine fills around it, a centre crop, or recomposed. */
export type EditFit = 'extend' | 'crop' | 'reframe'

/**
 * ControlNet on an edit (src/lib/image-inference/control.ts): `picture` is the version a picture source preprocesses or
 * draws from (left out: the picture being edited itself); a pose source needs none.
 */
export type EditControl = ImageControl & { picture?: { stackId: string; versionId: string } | null }

/**
 * What a queued version runs, kept with it (a restart runs it again from here). Sizes are text: "2048x2048" a box, "2x"
 * a scale, "4096" the longest side, "16:9" a shape at the engine's own size (edits and fills), "same" the source's size.
 */
export type EditRequest =
  /** an instruction edit (Qwen-Image 2.1), optionally with another picture as reference ("image 2") */
  | { operation: 'edit'; instruction: string; size?: string; fit?: EditFit; reference?: { stackId: string; versionId: string } | null; seed?: number | null; control?: EditControl }
  /** a new shape whose new space the engine fills (an extend edit): `instruction` says what goes there */
  | { operation: 'fill'; instruction: string; size: string; seed?: number | null }
  /** scaled to a size, no model */
  | { operation: 'resize'; size: string; fit: ResizeFit }
  /**
   * a model upscale to `size`, then a light redraw of fine detail at `strength` (0 none, the model upscale alone; up to
   * about 0.6 before it starts changing things); `prompt` says what to bring out; `upscaler` the upscale model: `photo`
   * for photographs (the default), `art` for illustrations, anime and renders, `kandinsky` for Kandinsky ImageSR 2.0
   */
  | { operation: 'enhance'; size: string; fit: ResizeFit; strength: number; prompt?: string; upscaler?: 'photo' | 'art' | 'kandinsky'; seed?: number | null }

/**
 * What happens when a version finishes: nothing, it becomes the stack's pick, it becomes the original (and the pick), or it
 * replaces the original (the old original is deleted, its other children now come from the new one). An enhancement with
 * `none` stays an improved version (never `pick`: an improved version is an output, not a version to work from).
 */
export type EditThen = 'none' | 'pick' | 'original' | 'replace'

/** What pruning keeps of each stack: its original only, or its original and its pick. */
export type EditKeep = 'original' | 'pick'

export type EditVersion = {
  id: string
  /** The version it was made from; null for the stack's root. */
  parentId: string | null
  operation: EditOperation
  status: EditVersionStatus
  /** A few words saying what it is ("Camera 45° to the left", "Enhanced to 2048×2048"); originals carry the file name. */
  label: string
  /** What it runs; null for a picture brought in. */
  request: EditRequest | null
  then: EditThen
  /**
   * An improved version: an enhancement of its parent kept apart from the history (the stack panel shows them on their
   * own). It is never edited, picked or worked from, and it goes when the picture is edited again. Making it the original
   * turns it into an ordinary version.
   */
  improved: boolean
  /** Versions queued by one request (16 shots, one batch over many stacks) share it. */
  batch: string | null
  by: 'user' | 'agent'
  /** The workflow and the exact parameters its run used (the seed drawn, sizes, LoRAs), once it ran. */
  workflow: string | null
  parameters: RunParameters
  /** Its picture once complete (always a PNG). */
  image: { width: number; height: number; bytes: number } | null
  error: string | null
  createdAt: number
  startedAt: number | null
  finishedAt: number | null
  /** What travels with the picture (src/lib/pictures/types.ts): where it came from, its lineage, its vision and judge records. Old versions have none. */
  picture?: StoredPicture
}

export type EditStack = {
  schemaVersion: 1
  kind: 'edit-stack'
  id: string
  name: string
  origin: EditOrigin
  /** The version that is this picture's original (what "make it the original" replaces). */
  original: string
  /** The version the gallery shows for the stack (its face): picked by the user or the agent, else the original. */
  pick: string
  /** Every version, in the order they were made. */
  versions: EditVersion[]
  createdAt: number
  updatedAt: number
}

/** One stack as the gallery lists it. */
export type EditStackSummary = {
  id: string
  name: string
  origin: EditOrigin['by']
  /** The pick's picture (null while the pick has none, e.g. it is the only version and failed). */
  face: { versionId: string; width: number; height: number } | null
  original: string
  /** complete versions of the history, the original included (improved versions not) */
  versions: number
  /** complete improved versions */
  improved: number
  /** versions queued or running */
  queued: number
  failed: number
  createdAt: number
  updatedAt: number
}

/** edit/boards/<id>/index.json: every stack of the board, newest first (derived; rebuilt from the stacks when missing). */
export type EditIndex = { schemaVersion: 1; kind: 'edit-index'; boardId: string; stacks: EditStackSummary[] }

export type EditBoardSummary = { id: string; name: string; description: string; stacks: number; queued: number; createdAt: number; updatedAt: number }

/** The gallery's filters: all, by where pictures came from (`library`: copied from another picture source), with edits, with work queued, with a failed version. */
export type EditStackFilter = 'all' | 'file' | 'library' | 'split' | 'edited' | 'queued' | 'failed'

/** A board's work as the UI shows it: what waits, what runs now (with its live run), what failed. */
export type EditQueueState = {
  queued: number
  running: { stackId: string; versionId: string; job: ImageJob | null }[]
  failed: number
}

/** A picture to bring into a board: a PNG (and a thumbnail, when there is one), and the stored block it keeps (a copy's, from `copyInto`; without one it reads as made by the plugin). */
export type EditImport = { png: Uint8Array; thumb?: Uint8Array | null; name: string; origin: EditOrigin; picture?: StoredPicture }

/** What a queued version is made from: the stack, the version it starts from, what it runs, what happens after. */
export type EditWork = {
  stackId: string
  /** the version it starts from (a stack's pick when the caller left it out) */
  from: string
  request: EditRequest
  then?: EditThen
  /** what it is called ("Shot 3 of 16 · camera 45° left"); made from the request when left out */
  label?: string
  batch?: string | null
  by: 'user' | 'agent'
}
