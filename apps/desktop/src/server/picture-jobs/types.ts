import type { ImageJob } from '~/lib/image-runs/types'
import type { PreviewFrame } from '~/server/comfy/client'
import type { ControlType, PoseJson } from '~/lib/image-inference/control'
import type { FaceChoice } from '~/lib/image-inference/face'
import type { LoraEntry, LoraStep, RunParameters } from '~/lib/image-inference/loras'
import type { LayoutElement } from '~/lib/image-inference/layout'
import type { EditFit } from '~/lib/image-inference/plan'
import type { RefineChoice } from '~/lib/image-inference/refine'
import type { AppPolicies } from '~/lib/policies/schema'
import type { SavedImage } from '~/server/image-runs/runner'
import type { Box, Point } from '~/server/cutout'

/**
 * Pictures made into any store: one description of a picture to make, whatever engine makes it and
 * wherever it is kept. The caller resolves its own choices (which engine, model and LoRAs, which pictures are the references)
 * and hands over plain data; `run.ts` resolves the active inference, plans the workflow and its parameters, fetches the
 * engine's files, runs it through the shared image runner, gives the finished PNG to the caller's `save` and lets the runner
 * queue vision on what was saved. Nothing here knows a page, a session or a pool.
 */

/** A picture a run is given: its bytes and the file name it travels under. */
export type PictureInput = { name: string; bytes: Uint8Array }

/** A ControlNet guide: a picture (made into the control map first when `preprocess`) or a pose, with how hard and over which steps it acts. */
export type PictureControl = { type: ControlType; strength?: number; start?: number; end?: number } & ({ picture: PictureInput; preprocess: boolean } | { pose: PoseJson }) & {
  poseModel?: 'adhit'
  /** A second guide at the same time (Qwen-Image 2.1 only): always a picture, with its own strength and steps. */
  second?: { type: ControlType; picture: PictureInput; preprocess: boolean; strength?: number; start?: number; end?: number }
}

/** A new picture from words, on any image engine. */
export type GenerateJob = {
  op: 'generate'
  engine: string
  /** The engine line's preset: when no model is named, the line's default model runs. */
  preset?: string | null
  model?: string | null
  /** The LoRA tree (base steps and merged groups). */
  loras?: LoraStep[]
  prompt: string
  /** More words joined to the prompt in the engine preset's own style (a look's style words). */
  more?: string[]
  negative?: string
  seed: number
  steps?: number | null
  /** An exact size, else `aspect` ("16:9" is H3's canvas, any `a:b` as written) at the model's own size, else `shape` the same way, else the model's own default. */
  width?: number | null
  height?: number | null
  aspect?: string | null
  shape?: { width: number; height: number } | null
  clipSkip?: number | null
  /** null runs the checkpoint's own VAE, '' the engine's standard one, a name that VAE. */
  vae?: string | null
  /** null or absent runs the engine's standard text encoder (the workflow's own), a name that installed file (engines with a text-encoder role). */
  textEncoder?: string | null
  /** The second pass and the face pass of engines that have them (null: the engine's default). */
  refine?: RefineChoice | null
  face?: FaceChoice | null
  /** Sampling as the picture setup sets it (null: the recipe's, else the workflow's). */
  sampler?: string | null
  scheduler?: string | null
  cfg?: number | null
  control?: PictureControl | null
  /**
   * Where each thing goes (engines with a `layout`): `prompt` is then the caption, citing each element as `{{0}}`, `{{1}}`…;
   * the planner composes both into the engine's own layout prompt (src/lib/image-inference/layout.ts).
   */
  layout?: LayoutElement[] | null
  /** Engines with a keyframe workflow (Krea 2) draw a new composition with up to three reference pictures. */
  references?: PictureInput[]
  /** Workflow parameters the engine declares, set as given (SDXL's, FLUX.1 [dev]'s guidance…); a name the workflow does not declare is refused. */
  extras?: Record<string, unknown>
}

/** An instruction edit on Qwen-Image 2.1 Edit: the picture, up to seven references (image 2…), a mask for a region redraw, a ControlNet guide. */
export type EditJob = {
  op: 'edit'
  /** The edit engine (Qwen-Image 2.1). */
  engine: string
  model?: string | null
  loras?: LoraEntry[]
  /** null or absent runs the engine's standard text encoder, a name that installed file (engines with a text-encoder role). */
  textEncoder?: string | null
  steps?: number | null
  sampler?: string | null
  scheduler?: string | null
  cfg?: number | null
  /** The negative prompt (the setup's), sent where the edit workflow takes one; empty: the recipe's. */
  negative?: string | null
  /**
   * The instruction with `<imageN>` already in it where it names a reference. On an img2img engine it is the whole prompt the
   * picture is redrawn from (`denoise`); with a `layout` it is the caption citing each element as `{{0}}`, `{{1}}`….
   */
  instruction: string
  /** Img2img engines: how much of the picture is redrawn (0–1; absent: the engine's default). */
  denoise?: number | null
  /** Where each thing goes (engines whose `layout` takes edits): rows that keep, move, add or remove elements. */
  layout?: LayoutElement[] | null
  /** The consistency workflow: the edit stays on the picture's own frame. */
  keepIdentity?: boolean
  seed: number
  image: PictureInput
  references?: PictureInput[]
  /** "2048x1152", "16:9", "same": the size the result comes out at (default: the picture's shape at the engine's own size). */
  size?: string | null
  fit?: EditFit
  control?: PictureControl | null
  /** White is redrawn: the edit runs on the whole picture and only the masked region of its result is kept. */
  mask?: PictureInput | null
  /** LoRAs added after the caller's own for this run only (a move's), and stages of `models/comfyui.json` fetched first. */
  addLoras?: LoraEntry[]
  stages?: string[]
  /** What the recipe calls it: an edit (default), a compose or a move. */
  as?: 'edit' | 'compose' | 'move'
  /** Workflow parameters the edit workflow declares, set as given (the encoder's `resolution`); a name the workflow does not declare is refused. */
  extras?: Record<string, unknown>
}

/** The engine's upscale-and-redraw: a model upscaler enlarges the picture, then a light redraw of fine detail. */
export type EnhanceJob = {
  op: 'enhance'
  engine: string
  model?: string | null
  image: PictureInput
  /** "2048x2048", "2x", "4096" (the longest side) or "same". */
  size: string
  strength: number
  upscaler?: 'photo' | 'art'
  prompt?: string
  seed: number
}

/** An object lifted out of a picture as an RGBA PNG, by a vision outline or by a phrase SAM 3.1 finds. */
export type CutoutJob = { op: 'cutout'; image: PictureInput; phrase?: string | null; outline?: Point[] | null }

export type PictureJob = GenerateJob | EditJob | EnhanceJob | CutoutJob

/** How a finished picture was made: the recipe the caller keeps, exactly as it ran. */
export type PictureResult = {
  kind: 'generate' | 'edit' | 'compose' | 'move' | 'enhance' | 'redraw' | 'cutout'
  engine: string
  workflow: string
  /** Every non-image parameter the run used (the seed it drew, its LoRA stack) with the notes of how its recipe was chosen. */
  params: RunParameters
  prompt: string
  seed: number
  models: { role: string; name: string }[]
  loras: LoraEntry[]
  /** Where a cutout sat in its source picture. */
  box?: Box
}

export type PictureHooks = {
  /** The run's owner in the shared image runner: the caller's id for the picture (a pool item). */
  ownerId: string
  workspaceId: string
  /** The policies accepted when the work was queued. */
  policies: AppPolicies
  signal: AbortSignal
  /** Reports the run's stage and progress in plain words (including the engine's file downloads and conversions). */
  progress: (stage: string, progress?: ImageJob['progress']) => void
  /** Sampling preview when the image engine supplies one. */
  preview?: (frame: PreviewFrame) => void
  /** Keeps the finished PNG where it belongs; the picture it returns is the one the runner reads with vision. Called once, with the recipe as it ran. */
  save: (png: Uint8Array, result: PictureResult) => Promise<SavedImage | void>
}
