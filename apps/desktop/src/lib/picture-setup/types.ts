import type { ImageEditChoice } from '~/lib/image-inference/config'
import type { FaceChoice } from '~/lib/image-inference/face'
import type { LoraStep } from '~/lib/image-inference/loras'
import type { RefineChoice } from '~/lib/image-inference/refine'
import type { JsonValue } from '~/lib/json'

/**
 * Picture setups: every place that makes pictures (Image › Make, Video › Scripts'
 * look, the image agents' workspace setup) chains levels of one setup. Each level sets only the fields it changes; a field no
 * level sets is the app's built-in value. The fields are data (fields.ts), so a later field (a new pass, a ComfyUI node's
 * parameter) is one declaration, not a change in every place.
 */

export type SetupSize = { width: number; height: number }

/** How much of a model's or LoRA's Weightroom page the agent reads: all of it, a short summary (base model, triggers, the gist), or none. */
export type CardUse = 'full' | 'short' | 'off'

/**
 * What the agent may do with LoRAs: `free` picks, adds and removes them as the request needs; `keep` uses the ones set and never
 * changes them; `none` runs without any LoRA and is told nothing about them.
 */
export type LoraPolicy = 'free' | 'keep' | 'none'

/** Every value a picture setup holds, filled in. */
export type PictureSetupValues = {
  /** the image engine (a registry id) */
  engine: string
  /** the engine's prompting preset (its line); null the engine's own */
  preset: string | null
  /** a model's loader name; '' the line's (or engine's) default */
  model: string
  loras: LoraStep[]
  /** set once an old stored strength 1 became null (follow the page) */
  loraStrengthFollows?: boolean
  /** '' the engine's standard VAE, null the checkpoint's own, else a name (engines with a VAE role) */
  vae: string | null
  /** '' (or null) the engine's standard text encoder, else an installed file's name (engines with a text-encoder role) */
  textEncoder: string | null
  clipSkip: number | null
  /** null: the model's recipe, else the preset's, else the workflow's default */
  steps: number | null
  /** a ComfyUI sampler name; null the recipe's (the LoRA's or model's page), else the workflow's */
  sampler: string | null
  /** a ComfyUI scheduler name; null the recipe's, else the workflow's. Set, it replaces a recipe's exact step schedule. */
  scheduler: string | null
  /** classifier-free guidance; null the recipe's, else the workflow's */
  cfg: number | null
  /** the negative prompt; null the model's or LoRA's recommended one, if any, else the preset's tags */
  negative: string | null
  /** the second pass: null the engine's default */
  refine: RefineChoice | null
  /** the face pass: null the engine's default */
  face: FaceChoice | null
  /** the size runs draw at when they ask for none; null the model's own */
  size: SetupSize | null
  /** edits: with the generation setup, or an engine of their own */
  edit: ImageEditChoice
  /** how much of the model's page the agent reads */
  modelCard: CardUse
  /** how much of each LoRA's page the agent reads */
  loraCards: CardUse
  /** the user's own words on how to prompt this model from its card ("ignore its example prompts; write short sentences") */
  cardPrompting: string
  loraPolicy: LoraPolicy
  /** workflow parameters by name (a ComfyUI node's input the engine's workflows declare), each inherited on its own */
  params: Record<string, JsonValue>
}

/** One level's own part: only what it sets (a field left out comes from above). */
export type PictureSetup = Partial<PictureSetupValues>

export type SetupFieldId = keyof PictureSetupValues

/** Where a level sits; its label is what the editor shows ("From the workspace", "From Characters"). */
export type SetupLevelKind = 'app' | 'workspace' | 'profile' | 'line' | 'folder' | 'session' | 'kind' | 'item' | 'board'
export type SetupLevelRef = { kind: SetupLevelKind; id: string; label: string }

/** One level of a chain, top first in a chain: the app, the workspace, then the place's own levels. */
export type SetupLevel = { ref: SetupLevelRef; set: PictureSetup | null | undefined }

/** A chain resolved: every value, and the level each came from (null: the app's built-in value). */
export type ResolvedSetup = {
  values: PictureSetupValues
  from: Record<SetupFieldId, SetupLevelRef | null>
  /** for `params`, the level each parameter came from */
  paramsFrom: Record<string, SetupLevelRef | null>
}
