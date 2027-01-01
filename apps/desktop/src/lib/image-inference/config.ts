import * as v from 'valibot'
import type { ModelSizes, SizePair } from '../../../../../infrastructure/weightroom/packages/core/src/sizes'
import type { ModelProfile } from '../../../../../infrastructure/weightroom/packages/core/src/profile'
import type { ModelSampling } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'
import type { ImageModelCatalog, ImageModelOption } from './catalog'
import type { ImageEngine, ImagePreset } from '../engines'
import { H3_CANVAS_ASPECTS, h3Canvas } from '../video/h3'
import type { H3Aspect } from '../video/types'
import { engineRegistry } from '../engines'
import type { AppCatalog } from '../catalog/schema'
import type { AppPolicies } from '../policies/schema'
import { HIDDEN_BY_NSFW_REASON } from '../models-policy/policy'
import { enginePrompting, type EngineText, type ImagePrompting, presetFor } from './prompting'
import type { LoraStep } from './loras'
import { flattenLoras, loraNames } from './loras'
import { createRefineChoiceSchema, type RefineChoice, type RefineSettings, resolveRefine } from './refine'
import { createFaceChoiceSchema, type FaceChoice, type FaceSettings, resolveFace } from './face'

/**
 * How an agent makes images, per workspace and agent profile (the image
 * scratchpad's and the hero designer's are separate): the engine that
 * generates, its model and an ordered LoRA stack, and what edits run on: the
 * same engine, model and LoRAs, or another engine with its own (an SDXL
 * checkpoint generates, Qwen-Image edits by instruction). Stored in the
 * workspace settings document (workspace/settings `agents.<profile>.imageInference`,
 * see src/server/image-inference/config-store.ts); a workspace without one
 * uses the defaults. Set with /config in the agent panel.
 */
export type LoraStrengthBounds = { min: number; max: number; default: number }

export type ImageModelChoice = {
  /** ComfyUI loader name of the model; '' runs the engine's default. */
  model: string
  /** Applied to every image the choice makes, an ordered LoRA tree (base steps and merged groups); any number (more than policies.images.loras.experimental is experimental), no duplicate names. */
  loras: LoraStep[]
  /** Set once the old hard default 1 was turned into null (follow the page); never set by hand. */
  loraStrengthFollows?: boolean
  /**
   * VAE override, for engines that take one (SDXL): '' is the engine's standard VAE once installed
   * (the checkpoint's own until then), null the checkpoint's own, a name that VAE. Ignored by others.
   */
  vae: string | null
  /**
   * Text-encoder file, for engines with a `text-encoder` role (FLUX 3 Klein): '' or null is the engine's standard (the workflow's
   * own runs), a name that installed file. Absent in older documents: the standard. Ignored by others.
   */
  textEncoder?: string | null
  /** Clip skip for engines that take one (SDXL); null uses the preset's (its sampling clip_layer). Ignored by others. */
  clipSkip: number | null
  /**
   * Sampling steps for this choice (a few-step LoRA or merge needs far fewer than its base model); null uses the model's
   * recipe or the preset's, else the engine workflow's own default. A step count asked for one run still wins.
   */
  steps: number | null
}

/** Edits run with the generation engine, model and LoRA, or on an engine of their own. */
export type ImageEditChoice = { use: 'generation' } | ({ use: 'engine'; engine: string } & ImageModelChoice)

/** What only generation chooses, besides the model: the second pass and the face pass (edits never have either). */
export type ImageGenerationChoice = ImageModelChoice & {
  /** Sampler, scheduler, CFG and negative prompt for this choice's runs (the picture setup's sampling fields); absent or null: the recipe's, else the workflow's. */
  sampler?: string | null
  scheduler?: string | null
  cfg?: number | null
  negative?: string | null
  /**
   * The second pass of the engine's generations (upscale and a light redraw, src/lib/image-inference/refine.ts): absent or null
   * uses the engine's declared default (none for an engine without one), `{ mode: 'off' }` turns it off, `{ mode: 'on', … }`
   * sets it. Ignored by engines without one.
   */
  refine?: RefineChoice | null
  /**
   * The face pass of the engine's generations (a detector finds the faces and each is redrawn, src/lib/image-inference/face.ts):
   * absent or null uses the engine's declared default (none for an engine without one), `{ mode: 'off' }` turns it off,
   * `{ mode: 'on', … }` sets it. Ignored by engines without one.
   */
  face?: FaceChoice | null
}

/**
 * How the agent uses the model's and LoRAs' pages and the LoRAs themselves (a picture setup's agent fields, lib/picture-setup):
 * absent is the full cards, no extra words and LoRAs at the agent's choice.
 */
export type ImageAgentUse = {
  modelCard?: 'full' | 'short' | 'off'
  loraCards?: 'full' | 'short' | 'off'
  /** the user's own words on how to prompt this model from its card */
  cardPrompting?: string
  loraPolicy?: 'free' | 'keep' | 'none'
}

/** Workflow parameters the setup sets by name (lib/picture-setup `registerSetupParams`: a ComfyUI input the engine's workflows declare). */
export type ImageWorkflowParams = Record<string, string | number | boolean>

export type ImageInferenceConfig = { engine: string } & ImageGenerationChoice & { edit: ImageEditChoice; agent?: ImageAgentUse; params?: ImageWorkflowParams }

/** The agent fields as a place that stores its own setup keeps them (Image Edit's boards and Detail sessions, LoRA Forge's sessions). */
export function createAgentUseSchema(textChars?: number) {
  const card = v.picklist(['full', 'short', 'off'])
  return v.strictObject({
    modelCard: v.optional(card),
    loraCards: v.optional(card),
    cardPrompting: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(textChars ?? 4000))),
    loraPolicy: v.optional(v.picklist(['free', 'keep', 'none'])),
  })
}

/** Value schemas use the candidate catalog and policies, including during source upgrades. */
export function createImageInferenceSchema(catalog: AppCatalog, policies: AppPolicies) {
const strength = policies.validation.loraStrength
const card = v.picklist(['full', 'short', 'off'])
const modelName = v.pipe(
  v.string(), v.trim(), v.maxLength(policies.validation.pathChars),
  v.check((name) => !/[\u0000-\u001f]/.test(name) && !name.startsWith('/') && !name.split(/[\\/]/).includes('..'), 'Model names are paths inside a ComfyUI models folder.'),
)

const engineId = v.picklist(engineRegistry(catalog).image.map((engine) => engine.id))

const strengthNum = v.pipe(v.number(), v.finite(), v.minValue(strength.min), v.maxValue(strength.max))
/** null: follow the LoRA's page recommendation, else the policy default. */
const stepStrength = v.nullable(strengthNum)

const loraEntry = v.strictObject({ name: v.pipe(modelName, v.minLength(1)), strength: strengthNum })

/** A tree step as JSON input: a base LoRA or a merged group (shares normalized on parse, `parseShares`-style but exact: positive numbers only here). */
const groupMember = v.strictObject({ name: v.pipe(modelName, v.minLength(1)), share: v.pipe(v.number(), v.finite(), v.minValue(0.0001)) })
const baseStep = v.strictObject({ kind: v.literal('base'), name: v.pipe(modelName, v.minLength(1)), strength: stepStrength })
const groupStep = v.strictObject({ kind: v.literal('group'), strength: stepStrength, members: v.pipe(v.array(groupMember), v.minLength(1)) })
const loraStep = v.variant('kind', [baseStep, groupStep])

/** `loras` accepts a tree (`LoraStep[]`, each with `kind`) or the legacy flat `LoraEntry[]` (each becomes one base step); output is always a tree. */
const loraTreeSchema = v.pipe(
  v.array(v.union([loraStep, loraEntry])),
  v.transform((list) => list.map((item): LoraStep => 'kind' in item ? item : { kind: 'base', name: item.name, strength: item.strength })),
  v.check((steps) => { const names = loraNames(steps); return new Set(names).size === names.length }, 'LoRA names in a tree must be unique.'),
)

/** Ordered LoRA trees the new field (`loras`) carries; `lora` (null or one entry) is the legacy single-LoRA field, accepted on input only. */
const choiceEntries = {
  model: modelName,
  lora: v.optional(v.nullable(loraEntry)),
  loras: v.optional(loraTreeSchema, []),
  /** Set once a stored 1 (the old hard default) was turned into null (follow the page); a 1 typed afterwards stays. */
  loraStrengthFollows: v.optional(v.boolean()),
  vae: v.optional(v.nullable(modelName), ''),
  textEncoder: v.optional(v.nullable(modelName), ''),
  clipSkip: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(policies.validation.clipSkip.min), v.maxValue(policies.validation.clipSkip.max))), null),
  steps: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(policies.images.steps.min), v.maxValue(policies.images.steps.max))), null),
}

/** Collapses the legacy `lora` field into `loras` (when `loras` was not itself given) and drops `lora` from the output. */
function withLoras<T extends { lora?: { name: string; strength: number } | null; loras: LoraStep[]; loraStrengthFollows?: boolean }>(value: T): Omit<T, 'lora'> & { loras: LoraStep[]; loraStrengthFollows: true } {
  const { lora, ...rest } = value
  const loras = rest.loras.length ? rest.loras : lora ? [{ kind: 'base' as const, name: lora.name, strength: lora.strength }] : []
  // one-time upgrade: a stored 1 was the old hard default, so it follows the LoRA's page now
  return { ...rest, loras: rest.loraStrengthFollows ? loras : loras.map((step): LoraStep => step.strength === 1 ? { ...step, strength: null } : step), loraStrengthFollows: true }
}

const editChoiceSchema = v.pipe(
  v.variant('use', [
    v.strictObject({ use: v.literal('generation') }),
    v.strictObject({ use: v.literal('engine'), engine: engineId, ...choiceEntries }),
  ]),
  v.transform((value) => value.use === 'generation' ? value : withLoras(value)),
)

/** The agent fields a picture setup may carry (`ImageAgentUse`); absent keeps the defaults. */
const agentSchema = v.optional(createAgentUseSchema(policies.validation.longTextChars))

/** Versioned settings always carry the explicit edit choice from their settings document. */
return v.pipe(
  v.strictObject({ engine: engineId, ...choiceEntries, refine: v.optional(v.nullable(createRefineChoiceSchema(policies)), null), face: v.optional(v.nullable(createFaceChoiceSchema(policies)), null),
    sampler: v.optional(v.nullable(v.pipe(v.string(), v.maxLength(64))), null), scheduler: v.optional(v.nullable(v.pipe(v.string(), v.maxLength(64))), null),
    cfg: v.optional(v.nullable(v.pipe(v.number(), v.minValue(0), v.maxValue(100))), null), negative: v.optional(v.nullable(v.pipe(v.string(), v.maxLength(policies.validation.longTextChars))), null), edit: editChoiceSchema, agent: agentSchema }),
  v.transform((value) => ({ ...withLoras(value), edit: value.edit })),
)
}

export function parseImageInferenceConfig(value: unknown, catalog: AppCatalog, policies: AppPolicies): ImageInferenceConfig {
  return v.parse(createImageInferenceSchema(catalog, policies), value) as ImageInferenceConfig
}

/** The engines whose installed models a config needs: the generation engine and, when edits have their own, theirs. */
export function inferenceEngines(config: ImageInferenceConfig): string[] {
  return config.edit.use === 'engine' && config.edit.engine !== config.engine ? [config.engine, config.edit.engine] : [config.engine]
}

/**
 * One engine choice resolved for a run: the engine, the preset its model's
 * family selects and the engine's text (both from the agent docs in effect),
 * and what weightroom knows about the model and its LoRA stack (title, family,
 * trigger words). Plain data, so it can travel to the UI and into run requests.
 */
export type ActiveImageEngine = {
  engine: string
  definition: ImageEngine
  preset: ImagePreset
  text: EngineText
  /**
   * null runs the workflow's own default model. `id` is its weightroom record; `docs` its page's usage text and example
   * prompts, `learned` the rules promoted for it in this workspace (both server only, src/server/image-inference/active.ts).
   */
  /**
   * Set when `model.name` is a virtual model (a Merge Exp candidate, `merge:<experiment>:<candidate>`): runs load `base`
   * (the model its sizes, sampling and preset come from) and pass `parameters` (the merge recipe) to the workflow, on `worker`;
   * server only (src/server/image-inference/virtual-models.ts).
   */
  merge?: { base: string; parameters: Record<string, string>; worker: 'comfyui' | 'comfyui-video'; title: string } | null
  model: {
    name: string | null; title: string | null; family: string | null; id?: string; /** the negative prompt and strength its Weightroom page recommends */ negativePrompt?: string | null; strength?: ModelStrength | null; /** the tags of its source page, from the catalog (they decide an automatic upscaler) */ tags?: string[]; docs?: ModelDocs; learned?: string[]
    /**
     * The checkpoint's prediction where its family has one (SDXL): 'v' for v-prediction, 'eps' for noise; null or absent when neither
     * is known. `predictionFrom` says where it comes from: Weightroom's record, or a guess from the file or version name (`vpred`,
     * `v-pred`), which the run treats as a guess.
     */
    prediction?: 'v' | 'eps' | null; predictionFrom?: 'record' | 'name' | null
    /** Zero terminal SNR (`ztsnr`) of a v-prediction checkpoint, as the record says; false when it does not. */
    zsnr?: boolean
    /**
     * Whether the checkpoint's own header carries the v-prediction keys, as the record says. false: the header lacks them, so ComfyUI
     * would sample it as noise prediction and the run sets ModelSamplingDiscrete itself; null when the record does not say.
     */
    predictionKeys?: boolean | null
  }
  /**
   * Weightroom's recommended sizes for the resolved generation model (server only); null when there is no model to ask
   * or Weightroom has nothing for it. Runs with no explicit or session size use `sizes.native`; with neither, the run
   * fails with a clear error instead of substituting a size (src/plugins/image-edit/make/server/session-jobs.ts).
   */
  sizes?: ModelSizes | null
  /** Weightroom's sampling recipe for the resolved model (steps, sampler, cfg, schedule, with its basis and sources), server only; null when none is known. */
  modelSampling?: ModelSampling | null
  /** The model assistant's profile of the resolved model (warnings, derived-from…), server only. */
  profile?: ModelProfile | null
  /** The Steps chosen in /config alone (`steps` also falls back to the preset's); null when none is chosen. */
  configSteps?: number | null
  /** The Sampler, Scheduler, CFG and Negative prompt chosen in /config (the picture setup) alone; null when none is chosen. */
  configSampler?: string | null
  configScheduler?: string | null
  configCfg?: number | null
  configNegative?: string | null
  /** VAE explicitly selected in the picture setup; the resolved VAE can instead be the installed standard. */
  configVae?: string | null
  /** The workflows of this choice that declare a `negative` parameter (server only): only they are sent a negative prompt (plan.ts). */
  negativeWorkflows?: string[]
  /**
   * The workflows of this choice that encode a text holding BREAK chunk by chunk (declare `negative_breaks`, and `prompt_breaks` when
   * they take a prompt; server only: SDXL's, through Impact Pack's wildcard encoder): plan.ts sets them when the text holds BREAK.
   */
  breakWorkflows?: string[]
  /** The workflows of this choice that declare a `sigmas` parameter (server only): runs on them plan their exact step schedule from the recipe (src/lib/image-inference/recipe.ts). */
  sigmaWorkflows?: string[]
  /**
   * The workflows of this choice that run a named scheduler (declare `scheduler` and no `sigmas`: SDXL, FLUX.1 [dev], Krea 2; server only):
   * they take the recipe's steps, sampler, scheduler and cfg too, and run on the preset and their own defaults where it sets none.
   */
  schedulerWorkflows?: string[]
  /**
   * The edit workflows of this choice that extend on a canvas of their own (declare `offset_x`, server only): the source at
   * its place over a blurred copy of it, which Krea 2 continues. The others take the source alone at its placed size and
   * sample a new frame around it: Qwen-Image centers every reference in its frame, so a canvas would only be copied.
   */
  canvasWorkflows?: string[]
  /** How the agent uses the cards and LoRAs (the picture setup's agent fields, `ImageAgentUse`); absent is the defaults. Carried, never changed here. */
  agent?: ImageAgentUse
  /** The setup's workflow parameters for this engine (planGeneration/planEdit send the ones its workflow declares). */
  params?: ImageWorkflowParams
  /** The chosen LoRA tree, as saved (base steps and merged groups), unresolved. */
  loraTree: LoraStep[]
  /** The tree flattened to its effective LoRAs, in order, each resolved against the catalog (title, trigger words, weightroom id, docs, learned rules). */
  loras: ActiveLora[]
  /** The VAE override a run passes; null runs the checkpoint's own (and always for engines without one). */
  vae: { name: string; title: string | null } | null
  /** The text-encoder file a run passes; null runs the engine's standard (and always for engines without a text-encoder role). */
  textEncoder?: { name: string; title: string | null } | null
  /** The unconditional twin a run passes (the `uncond` parameter: Ideogram 4's negative pass); absent or null runs the workflow's own. */
  uncond?: { name: string; title: string | null } | null
  /** The second pass generations make (the choice, else the engine's default); null for none, always for edits and engines without one. */
  refine?: RefineSettings | null
  /** The face pass generations make (the choice, else the engine's default); null for none, always for edits and engines without one. */
  face?: FaceSettings | null
  /** The clip skip runs use: the chosen one, else the preset's; null for engines without one. */
  clipSkip: number | null
  /** The steps runs use unless one asks for its own: the chosen ones, else the preset's; null leaves it to `workflowSteps`. */
  steps: number | null
  /**
   * The steps this choice's engine workflow declares as its own default (the catalog's: the generate workflow's for
   * generation, the edit workflow's for edits), used when nothing chosen sets steps (`runSteps`); null when unknown.
   */
  workflowSteps?: number | null
  /**
   * What every run sends besides prompt, size, steps and seed (sampler, scheduler, cfg…): the preset's sampling over the
   * workflow's own defaults, so the guide shows exactly what runs use. The server fills in the workflow defaults
   * (src/server/image-inference/active.ts); resolved without them it is the preset's alone.
   */
  sampling: Record<string, string | number>
  /**
   * Saved choices the workspace's NSFW setting hides (reason "Hidden by the NSFW setting"). A choice with
   * any is invalid: runs are refused and /config requires a new choice; nothing is substituted.
   */
  invalid?: ImageChoiceProblem[]
}

/** A recommended LoRA strength from Weightroom (its `strength` field), with where it comes from. */
export type ModelStrength = { recommended: number | null; min: number | null; max: number | null; basis: string }

export type ImageChoiceProblem = { field: 'model' | 'lora' | 'vae' | 'textEncoder'; name: string; reason: string }

/** A LoRA of a resolved stack: the chosen name/strength plus what weightroom and this workspace know about it. */
export type ActiveLora = {
  name: string; strength: number; title: string | null; triggerWords: string[]; id?: string; docs?: ModelDocs; learned?: string[]
  /** The negative prompt and strength the LoRA's Weightroom page recommends, when it gives any. */
  negativePrompt?: string | null; suggested?: ModelStrength | null
  /** This LoRA's own recipe (a turbo LoRA fixes `loraStrength`, steps, cfg and schedule) and profile from Weightroom, server only. */
  sampling?: ModelSampling | null
  profile?: ModelProfile | null
}

/** One of MiniMax H3's shapes as a model draws it best (`sizeAtModelScale` of H3's canvas): a video's first frame at it is never stretched. */
export type VideoSize = { aspect: Exclude<H3Aspect, 'auto'>; width: number; height: number }

/**
 * A model's sizes as its engine offers them: `quick` leading sizes are the engine's default size class (`performance.megapixels`),
 * the rest the model's own full sizes. `video`: MiniMax H3's shapes at the model's own size, for pictures that become a
 * video's first frame. Absent: the model's sizes as they are.
 */
export type EngineSizes = ModelSizes & { quick?: number; video?: VideoSize[]; h3?: H3SizeTier[] }

/**
 * MiniMax H3's sizes in tiers, for every shape H3 takes: its own canvas (`scale` 1, what H3 renders at: 1344×768 for 16:9), half
 * again that and twice it, sides snapped to the model's `multipleOf` (else 32), each kept only within the model's own side and area
 * bounds. A picture drawn at any of them becomes a video's first frame without stretching; the standard one is also the size
 * concept LoRAs are mostly made at (about 1 megapixel).
 */
export type H3SizeTier = VideoSize & { scale: (typeof H3_SIZE_SCALES)[number] }
export const H3_SIZE_SCALES = [1, 1.5, 2] as const

function h3Tiers(sizes: Pick<ModelSizes, 'multipleOf' | 'edge' | 'megapixels'>): H3SizeTier[] {
  const multiple = sizes.multipleOf ?? 32
  const snapped = (value: number) => Math.max(multiple, Math.round(value / multiple) * multiple)
  return H3_CANVAS_ASPECTS.flatMap((aspect) => H3_SIZE_SCALES.flatMap((scale): H3SizeTier[] => {
    const canvas = h3Canvas(aspect)
    const width = snapped(canvas.width * scale)
    const height = snapped(canvas.height * scale)
    return withinModel(sizes, width, height) ? [{ aspect, scale, width, height }] : []
  }))
}

const gcd = (a: number, b: number): number => b === 0 ? a : gcd(b, a % b)

/**
 * A model's smallest side, read for its sources' square sizes ("1024 ~ 2048"): a square at least that big, or any other shape
 * with about as many pixels (within 5%), so 1344×768 and 1360×768 run on a 1024-minimum model while 21:9's 1472×640 does not.
 */
function aboveEdge(min: number | null | undefined, width: number, height: number): boolean {
  return min == null || Math.min(width, height) >= min || width * height >= 0.95 * min * min
}

/** Whether a size is within a model's own side and area bounds. */
function withinModel(sizes: Pick<ModelSizes, 'edge' | 'megapixels'>, width: number, height: number): boolean {
  const { edge, megapixels } = sizes
  const area = (width * height) / (1024 * 1024)
  return aboveEdge(edge?.min, width, height) && (edge?.max == null || Math.max(width, height) <= edge.max)
    && (megapixels?.min == null || area >= megapixels.min) && (megapixels?.max == null || area <= megapixels.max)
}

/** The longest side a size is looked for up to. */
const SIDE_LIMIT = 8192

/**
 * `shape` exactly (its width-to-height ratio, never approximated) at the size a model draws best: sides in the model's
 * `multipleOf` (else 32), the area nearest its native size's but never below the shape's own (H3 would only scale a smaller
 * picture up), within the model's own side and area bounds; null when no size of exactly that shape fits them (Krea 2's
 * sides run 1024–2048, so it has no 21:9). H3's 16:9 canvas, 1344×768, is 2688×1536
 * on Qwen-Image 2.1 (native 2K), 1792×1024 on Krea 2 and stays 1344×768 on SDXL and FLUX.1 [dev]: a picture drawn at it
 * becomes a video's first frame unstretched, at the model's own resolution.
 */
export function sizeAtModelScale(shape: { width: number; height: number }, sizes: Pick<ModelSizes, 'native' | 'multipleOf' | 'edge' | 'megapixels'>): { width: number; height: number } | null {
  if (!Number.isInteger(shape.width) || !Number.isInteger(shape.height) || shape.width <= 0 || shape.height <= 0) return null
  const divisor = gcd(shape.width, shape.height)
  const across = shape.width / divisor
  const down = shape.height / divisor
  const multiple = sizes.multipleOf ?? 32
  // the smallest whole step that keeps both sides multiples of the model's
  const a = multiple / gcd(across, multiple)
  const b = multiple / gcd(down, multiple)
  const step = (a / gcd(a, b)) * b
  const own = shape.width * shape.height
  const target = Math.max(sizes.native[0] * sizes.native[1], own)
  let best: { width: number; height: number } | null = null
  // a size at least as big as the shape itself wins over a smaller one; then the area nearest the target
  const rank = (size: { width: number; height: number }) => [size.width * size.height >= own ? 0 : 1, Math.abs(size.width * size.height - target)] as const
  for (let unit = step; Math.max(across, down) * unit <= SIDE_LIMIT; unit += step) {
    const size = { width: across * unit, height: down * unit }
    if (!withinModel(sizes, size.width, size.height)) continue
    const [big, near] = rank(size)
    if (!best) { best = size; continue }
    const [bestBig, bestNear] = rank(best)
    if (big < bestBig || (big === bestBig && near < bestNear)) best = size
  }
  return best
}

/** The model's sizes within an engine's default size class (`performance.megapixels`), as `engineSizes` describes. */
function withinCeiling(sizes: ModelSizes, ceiling: number | undefined): ModelSizes & { quick?: number } {
  if (!ceiling) return sizes
  const target = Math.max(ceiling, sizes.megapixels?.min ?? 0)
  const multiple = sizes.multipleOf ?? 32
  const fit = ([width, height]: SizePair): SizePair => {
    const area = (width * height) / (1024 * 1024)
    if (area <= target) return [width, height]
    const scale = Math.sqrt(target / area)
    const snap = (side: number) => Math.max(multiple, Math.floor((side * scale) / multiple) * multiple)
    return [snap(width), snap(height)]
  }
  const key = (pair: SizePair) => pair.join('x')
  const quick = [...new Map(sizes.sizes.map(fit).map((pair) => [key(pair), pair] as const)).values()]
  const native = fit(sizes.native)
  if (key(native) === key(sizes.native) && quick.map(key).join() === sizes.sizes.map(key).join()) return sizes
  const full = sizes.sizes.filter((pair) => !quick.some((item) => key(item) === key(pair)))
  return { ...sizes, native, sizes: [...quick, ...full], quick: quick.length, basis: `${sizes.basis}, ${target} MP by default on this engine` }
}

/**
 * A model's recommended sizes as its engine runs them by default. An engine with a ceiling (`performance.megapixels`) scales
 * the default (native) size down to it (never below the model's own minimum area) and offers every listed shape at that
 * size first (`quick` of them), then the model's own full sizes; sides snap down to the model's `multipleOf` (else 32), each
 * size once. Every model also gets MiniMax H3's shapes at its own size (`video`, `sizeAtModelScale`), and an engine with a
 * `defaultAspect` runs that one by default: Qwen-Image 2.1 draws at its native 2K, 2688×1536 (H3's 16:9) unless a size is
 * chosen. Any other size can be asked for explicitly within the model's own bounds (`resolveImageSize`).
 */
/** The common picture shapes offered beside a model's own size when its sources name only that one. */
const COMMON_SHAPES: readonly SizePair[] = [[1, 1], [4, 3], [3, 4], [3, 2], [2, 3], [16, 9], [9, 16], [21, 9], [9, 21]]

/**
 * A model whose sources name one size only (its native: "1024×1024" from a template) still offers the common shapes at that
 * pixel count, snapped to its multiple and within its largest edge, so a picker always has shapes to choose; listed sizes stay first.
 */
export function withCommonShapes(sizes: ModelSizes): ModelSizes {
  if (sizes.sizes.length > 1) return sizes
  const [width, height] = sizes.native
  const area = width * height
  const multiple = sizes.multipleOf ?? 16
  const snap = (value: number) => Math.max(multiple, Math.round(value / multiple) * multiple)
  const largest = sizes.edge?.max ?? Infinity
  const seen = new Set([`${width}x${height}`])
  const extra: SizePair[] = []
  for (const [a, b] of COMMON_SHAPES) {
    const pair: SizePair = [snap(Math.sqrt(area * a / b)), snap(Math.sqrt(area * b / a))]
    const key = `${pair[0]}x${pair[1]}`
    if (seen.has(key) || Math.max(...pair) > largest) continue
    seen.add(key)
    extra.push(pair)
  }
  if (!extra.length) return sizes
  return { ...sizes, sizes: [sizes.native, ...extra], basis: `${sizes.basis}; other shapes at the same pixel count` }
}

export function engineSizes(sizes: ModelSizes | null | undefined, engine: Pick<ImageEngine, 'performance' | 'defaultAspect'> | null | undefined): EngineSizes | null {
  if (!sizes) return null
  const run = withinCeiling(withCommonShapes(sizes), engine?.performance?.megapixels)
  const video = H3_CANVAS_ASPECTS.flatMap((aspect): VideoSize[] => {
    const size = sizeAtModelScale(h3Canvas(aspect), run)
    return size ? [{ aspect, ...size }] : []
  })
  const h3 = h3Tiers(sizes)
  const preferred = engine?.defaultAspect ? video.find((size) => size.aspect === engine.defaultAspect) : undefined
  if (!preferred) return { ...run, video, h3 }
  return { ...run, video, h3, native: [preferred.width, preferred.height], basis: `${run.basis}; ${preferred.aspect} by default, the shape MiniMax H3 takes as it is` }
}

/**
 * The size a run uses: an explicit request, else a session/hero override, else the model's own native size
 * (Weightroom `ModelSizes`); with none known the run fails instead of substituting a bundled default. An explicit
 * or overridden size is snapped to the model's `multipleOf` (else the policy bound's) and rejected outside the
 * policy bounds or the model's own `edge`/`megapixels` range. Shared by image sessions (session-jobs.ts) and heroes
 * (hero-store.ts), so both validate the same way.
 */
/** The selected Adhit pose workflow has its own size contract, independent of the configured Krea model card. */
export function generationSizes(inference: Pick<ActiveImageEngine, 'engine' | 'params' | 'sizes'>, control?: { type: string } | null): ModelSizes | null | undefined {
  if (inference.engine !== 'krea2' || inference.params?.krea_pose_model !== 'adhit' || (control && control.type !== 'pose')) return inference.sizes
  return {
    ...(inference.sizes ?? { native: [1024, 1024], sizes: [[1024, 1024]], from: 'family', basis: 'Adhit Krea pose', sources: [] }),
    multipleOf: 16, edge: { min: 256, max: 4096 }, megapixels: null,
  }
}

export function resolveImageSize(
  explicit: { width?: number; height?: number } | null | undefined,
  override: { width: number; height: number } | null | undefined,
  sizes: ModelSizes | null | undefined,
  bounds: { min: number; max: number; multiple: number },
  modelLabel: string,
): { width: number; height: number } {
  const requested = explicit?.width != null && explicit?.height != null ? { width: explicit.width, height: explicit.height } : override ?? null
  if (!requested) {
    if (!sizes) throw new Error(`No size is known for ${modelLabel}; set one in /config → Size.`)
    return { width: sizes.native[0], height: sizes.native[1] }
  }
  const multiple = sizes?.multipleOf ?? bounds.multiple
  const snap = (value: number) => Math.max(multiple, Math.round(value / multiple) * multiple)
  const width = snap(requested.width)
  const height = snap(requested.height)
  for (const [label, value] of [['Width', width], ['Height', height]] as const) {
    if (value < bounds.min || value > bounds.max) throw new Error(`${label} must be between ${bounds.min} and ${bounds.max} pixels.`)
  }
  const edge = sizes?.edge
  if (edge && (!aboveEdge(edge.min, width, height) || (edge.max != null && (width > edge.max || height > edge.max)))) {
    throw new Error(`${modelLabel} needs each side between ${edge.min ?? bounds.min} and ${edge.max ?? bounds.max} pixels.`)
  }
  const megapixels = sizes?.megapixels
  if (megapixels) {
    const mp = (width * height) / (1024 * 1024)
    if ((megapixels.min != null && mp < megapixels.min) || (megapixels.max != null && mp > megapixels.max)) {
      throw new Error(`${modelLabel} needs a total size between ${megapixels.min ?? 0} and ${megapixels.max ?? '∞'} megapixels.`)
    }
  }
  return { width, height }
}

/**
 * An automatic size: the model's listed size whose aspect is closest to `aspect` ("2:3" when it says none, portrait
 * first among ties). When the closest listed aspect is more than 10% off and the model gives an
 * `edge`/`megapixels` range, one is derived at the native area instead, snapped to `multipleOf` (or 64 when the
 * model declares none). No size known throws, like `resolveImageSize`.
 */
export function autoSize(sizes: ModelSizes | null | undefined, aspect: string, modelLabel: string): { width: number; height: number } {
  if (!sizes) throw new Error(`No size is known for ${modelLabel}; set a size.`)
  const [aw, ah] = aspect.split(':').map(Number)
  const target = aw > 0 && ah > 0 ? aw / ah : 2 / 3
  const candidates = sizes.sizes.length ? sizes.sizes : [sizes.native]
  let best = candidates[0]
  let bestDiff = Infinity
  for (const candidate of candidates) {
    const diff = Math.abs(candidate[0] / candidate[1] - target)
    // ties keep the first (portrait-first, since the plan lists portrait sizes first)
    if (diff < bestDiff) { bestDiff = diff; best = candidate }
  }
  if (bestDiff / target > 0.1 && (sizes.edge || sizes.megapixels)) {
    // the aspect at the native area, then scaled into the model's own side and area bounds (Krea 2's sides start at 1024)
    const area = sizes.native[0] * sizes.native[1]
    let height = Math.sqrt(area / target)
    let width = area / height
    const scale = (factor: number) => { width *= factor; height *= factor }
    const { edge, megapixels } = sizes
    if (!aboveEdge(edge?.min, width, height)) scale(edge!.min! / Math.sqrt(width * height))
    if (edge?.max != null && Math.max(width, height) > edge.max) scale(edge.max / Math.max(width, height))
    const mp = () => (width * height) / (1024 * 1024)
    if (megapixels?.max != null && mp() > megapixels.max) scale(Math.sqrt(megapixels.max / mp()))
    if (megapixels?.min != null && mp() < megapixels.min) scale(Math.sqrt(megapixels.min / mp()))
    const multiple = sizes.multipleOf ?? 64
    // snapped inward from a maximum and outward from a minimum, so snapping never leaves the bounds
    const snap = (value: number) => {
      const down = Math.floor(value / multiple) * multiple
      const up = Math.ceil(value / multiple) * multiple
      if (edge?.min != null && Math.round(value) >= edge.min && down < edge.min) return up
      if (edge?.max != null && up > edge.max) return down
      return Math.max(multiple, Math.round(value / multiple) * multiple)
    }
    return { width: snap(width), height: snap(height) }
  }
  return { width: best[0], height: best[1] }
}

/** The first invalid choice a run would use (generation, or edits when `edit`), or null. */
export function inferenceProblem(active: ActiveImageInference, edit = false): ImageChoiceProblem | null {
  return (edit ? active.edit : active).invalid?.[0] ?? null
}

/**
 * A model's or LoRA's page as agents read it (src/server/image-inference/model-docs.ts): the whole page Weightroom kept
 * (description, every version's notes, details), its trigger words, base model and tags, and its example prompts with
 * their settings and LoRAs. Added to the agent's rules on the server only.
 */
export type ModelDocs = {
  title: string
  url: string | null
  creator: string | null
  /** The base model as the source writes it ("Illustrious", "Flux.1 D"), when Weightroom kept it. */
  baseModel: string | null
  family: string | null
  triggerWords: string[]
  tags: string[]
  /** The whole page as plain text: the model's description, every version's notes and the details, as Weightroom kept them. */
  text: string
  /** Every distinct prompt the page's example images were made with, with negative prompt, settings and the LoRAs used. */
  examples: { prompt: string; negative: string | null; settings?: string | null; loras?: string[] }[]
  /** LoRAs the model's example images were made with (resources/civitaiResources, `Lora hashes`, `<lora:name:weight>`), most used first, median weight. */
  loras: { name: string; weight: number | null; count: number; versionId?: number }[]
  /** How many example images were read to find `loras` (companionLoras' `of`). */
  loraSample: number
  /** What the model assistant learned about the model (Weightroom's research notes), newest first; empty when there are none. */
  notes: { topic: string; verdict: string; text: string; prompting: string | null; strength: number | null; author: string }[]
  /** The model assistant's profile of the model, read from its page and sources with every claim quoted: what it is, how to prompt it, its trigger words, its warnings; absent until the assistant has read it. */
  learned?: { summary: string | null; promptStyle: string | null; triggerWords: string[]; warnings: string[] } | null
  /** How the model came to be when AIStudio made it (a merge of other models, a forged LoRA), with its parents; null for a downloaded one. */
  lineage?: { via: 'merge' | 'forge'; method: string | null; parents: { name: string; role: string; record: string | null; triggerWords: string[] }[] } | null
}

/** The config resolved for a run: generation (the top level) and edits. */
export type ActiveImageInference = ActiveImageEngine & { edit: ActiveImageEngine }

/** An engine's catalog, or null when weightroom could not be read (names stay, the engine's own preset applies). */
export type CatalogLookup = (engine: string) => ImageModelCatalog | null

/**
 * A checkpoint option's prediction facts as the model of a resolved choice carries them: only those the library gave, so a
 * model without them keeps no keys at all (src/server/image-inference/catalog.ts `predictionFacts`).
 */
export function predictionFactsOf(option: Pick<ImageModelOption, 'prediction' | 'predictionFrom' | 'zsnr' | 'predictionKeys'>): Pick<ActiveImageEngine['model'], 'prediction' | 'predictionFrom' | 'zsnr' | 'predictionKeys'> {
  return {
    ...(option.prediction !== undefined ? { prediction: option.prediction } : {}),
    ...(option.predictionFrom !== undefined ? { predictionFrom: option.predictionFrom } : {}),
    ...(option.zsnr !== undefined ? { zsnr: option.zsnr } : {}),
    ...(option.predictionKeys !== undefined ? { predictionKeys: option.predictionKeys } : {}),
  }
}

/** A preset's steps (a few-step model's), from its sampling. */
export function presetSteps(preset: ImagePreset): number | null {
  const steps = preset.sampling.steps
  return typeof steps === 'number' && Number.isInteger(steps) && steps > 0 ? steps : null
}

/** A preset's clip skip, from its sampling's clip_layer (-2 → 2). */
export function presetClipSkip(preset: ImagePreset): number | null {
  const layer = preset.sampling.clip_layer
  return typeof layer === 'number' && layer < 0 ? -layer : null
}

function resolveChoice(engineId: string, choice: ImageGenerationChoice, catalog: ImageModelCatalog | null, prompting: ImagePrompting, role: 'generate' | 'edit', bounds: LoraStrengthBounds): ActiveImageEngine {
  const { definition: engine, presets, ...text } = enginePrompting(prompting, engineId)
  const name = choice.model || catalog?.defaultModel || null
  const model = name ? catalog?.models.find((option) => option.name === name) : undefined
  const preset = presetFor(presets, model?.lineage ?? [])
  const standard = catalog?.standardVae?.installed ? catalog.standardVae.name : null
  const vae = !engine.vae || choice.vae === null ? null : choice.vae || standard
  const textEncoder = engine.textEncoder ? choice.textEncoder || null : null
  const hidden = (name: string | null | undefined) => Boolean(name && catalog?.blocked?.some((option) => option.name === name))
  // a null strength follows the LoRA's page recommendation (clamped to the policy), else the policy default
  const followed = (name: string): number => {
    const rec = catalog?.loras.find((option) => option.name === name)?.strength?.recommended
    return typeof rec === 'number' && Number.isFinite(rec) ? Math.min(bounds.max, Math.max(bounds.min, Math.round(rec * 100) / 100)) : bounds.default
  }
  const tree = choice.loras.map((step): LoraStep => step.strength !== null ? step : { ...step, strength: step.kind === 'base' ? followed(step.name) : followed(step.members[0]!.name) })
  const flat = flattenLoras(choice.loras, bounds.default, followed)
  const invalid: ImageChoiceProblem[] = [
    ...(hidden(name) ? [{ field: 'model' as const, name: name!, reason: HIDDEN_BY_NSFW_REASON }] : []),
    ...flat.filter((entry) => hidden(entry.name)).map((entry) => ({ field: 'lora' as const, name: entry.name, reason: HIDDEN_BY_NSFW_REASON })),
    ...(hidden(vae) ? [{ field: 'vae' as const, name: vae!, reason: HIDDEN_BY_NSFW_REASON }] : []),
    ...(hidden(textEncoder) ? [{ field: 'textEncoder' as const, name: textEncoder!, reason: HIDDEN_BY_NSFW_REASON }] : []),
  ]
  const loras: ActiveLora[] = flat.map((entry) => {
    const found = catalog?.loras.find((option) => option.name === entry.name)
    return { ...entry, title: found?.title ?? null, triggerWords: found?.triggerWords ?? [], ...(found ? { id: found.id, negativePrompt: found.negativePrompt ?? null, suggested: found.strength ?? null } : {}) }
  })
  return {
    ...(invalid.length ? { invalid } : {}),
    engine: engine.id,
    definition: engine,
    preset,
    text,
    model: { name, title: model?.title ?? null, family: model?.family ?? null, ...(model ? { id: model.id, negativePrompt: model.negativePrompt ?? null, strength: model.strength ?? null, ...(model.tags ? { tags: model.tags } : {}), ...predictionFactsOf(model) } : {}) },
    loraTree: tree,
    loras,
    vae: vae ? { name: vae, title: catalog?.vaes.find((option) => option.name === vae)?.title ?? null } : null,
    textEncoder: textEncoder ? { name: textEncoder, title: catalog?.textEncoders?.find((option) => option.name === textEncoder)?.title ?? null } : null,
    clipSkip: engine.clipSkip ? choice.clipSkip ?? presetClipSkip(preset) : null,
    refine: role === 'generate' ? resolveRefine(engine.refine, choice.refine) : null,
    face: role === 'generate' ? resolveFace(engine.face, choice.face) : null,
    steps: choice.steps ?? presetSteps(preset),
    configSteps: choice.steps,
    configSampler: choice.sampler ?? null, configScheduler: choice.scheduler ?? null, configCfg: choice.cfg ?? null, configNegative: choice.negative ?? null, configVae: choice.vae || null,
    workflowSteps: (role === 'edit' ? catalog?.editSteps : catalog?.defaultSteps) ?? null,
    sampling: { ...preset.sampling },
  }
}

/** Resolve a config against its engines' catalogs and the prompting in effect (src/lib/image-inference/prompting.ts). */
export function resolveImageInference(config: ImageInferenceConfig, catalogs: CatalogLookup, prompting: ImagePrompting, bounds: LoraStrengthBounds = { min: 0, max: 2, default: 1 }): ActiveImageInference {
  const agent = config.agent ? { agent: config.agent } : {}
  // the setup's workflow parameters belong to its engine: generation and edits on the same engine take them, another edit engine does not
  const params = config.params && Object.keys(config.params).length ? { params: config.params } : {}
  const generation = { ...resolveChoice(config.engine, config, catalogs(config.engine), prompting, 'generate', bounds), ...agent, ...params }
  // edits with the generation setup run the same engine's edit workflow, with its own default steps
  const edit = config.edit.use === 'generation'
    ? { ...generation, refine: null, face: null, workflowSteps: catalogs(config.engine)?.editSteps ?? null }
    : { ...resolveChoice(config.edit.engine, config.edit, catalogs(config.edit.engine), prompting, 'edit', bounds), ...agent }
  return { ...generation, edit: { ...edit } }
}
