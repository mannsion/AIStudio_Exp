import * as v from 'valibot'
import { poseJsonSchema } from './control-schema'
import type { ActiveImageEngine, ActiveImageInference } from './config'
import { engineRegistry, type ImageEngine } from '../engines'
import { composePrompt, promptCapProblem } from './prompt'
import { flattenLoras, type LoraEntry, type RunParameters } from './loras'
import { recipeKind, recipeSampling, resolveRecipe, type StepSources } from './recipe'
import { sigmasFor } from './schedule'
import { KANDINSKY_IMAGESR_WORKFLOW, modelLookOf, outputSize, refineParameters } from './refine'
import { faceParameters } from './face'
import type { ImageControl } from './control'
import { composeLayout, layoutProblem, layoutTokens, type LayoutElement } from './layout'
import { controlParameters, controlWorkflow } from './control-plan'
import { detailParameters, resolveDetail, type DetailBounds, type DetailRequest } from './detail'
import { setupParamsFor } from '../picture-setup/fields'
import './workflow-params'

/**
 * Engine → workflow and parameters for one run: which workflow file runs, the
 * exact prompt it gets (composed with the preset's tags and the trigger words
 * of every LoRA in the stack) and every parameter to record. The image
 * session and hero runs both plan through here; replays reuse what was
 * recorded instead.
 */
export type PlannedRun = { workflow: string; prompt: string; parameters: Record<string, string | number | boolean | LoraEntry[]> }

/**
 * `steps`: this run's own choice; else the /config choice's or its preset's (`active.steps`), else `defaultSteps` (an
 * owner's own Steps setting: a hero's), else the engine workflow's default (`active.workflowSteps`), else `fallbackSteps`
 * (an image session's engine-agnostic default). See `runSteps`.
 */
export type GenerationInput = {
  prompt: string; negative?: string; width: number; height: number; seed: number; clipSkip?: number | null; control?: ImageControl
  /** Where each thing goes (engines with a `layout`): `prompt` is the caption citing each element as `{{0}}`, `{{1}}`… (layout.ts). */
  layout?: LayoutElement[] | null
  /** The policy's image bounds (images.dimensions): the largest side a second pass's picture may reach, and the step its sides snap to. */
  bounds?: { max: number; multiple: number }
  /** A detail pass after the others (detail.ts): one body region redrawn from its own prompt; `detailBounds` the policy's bounds of what it may set. */
  detail?: DetailRequest
  detailBounds?: DetailBounds
} & StepSources

/** An edit as the engine does it: a written instruction (Qwen edit) or a full prompt re-drawn over the source (img2img). */
export type ImageEditInput =
  | { mode: 'instruction'; instruction: string; keepFrame: boolean; control?: ImageControl; /** engines whose `layout` takes edits: the instruction is the caption */ layout?: LayoutElement[] | null }
  | { mode: 'img2img'; prompt: string; negative?: string; denoise: number; clipSkip?: number | null; control?: ImageControl }

type Size = { width: number; height: number }

/**
 * How an edit takes a new shape: `extend` keeps the whole picture and has the engine fill the new space around it,
 * `crop` cuts the new shape from its middle, `reframe` samples a new frame with the source as a reference (the engine
 * recomposes the scene). Instruction engines do all three; img2img engines redraw the source's own pixels, so only crop.
 */
export type EditFit = 'extend' | 'crop' | 'reframe'

/** What an edit is asked to come out as: `size` "1920x1080", an aspect ratio "16:10", or "same"; `fit` for a new shape. */
export type EditSizeRequest = { size?: string; fit?: EditFit }

/**
 * An edit's output and how the source becomes it: `scale` resizes it (same shape), `crop`, `extend` (`place`: where the
 * whole source sits in the new frame, at its own shape; the engine draws the rest) and `reframe` as `EditFit` says.
 */
export type EditOutput = Size & { fit: 'scale' | EditFit; place?: Size & { x: number; y: number } }

/**
 * The size and shape an edit comes out at. Asked for none, the source's shape at the engine's own size (its
 * `performance.megapixels`, else its model's default area: Qwen-Image's 2688×1536, about 4 MP): a small pasted picture
 * comes out sharp and a huge photo is not edited at full size. "same" keeps the source's size; "W x H" and "a:b" set it (an aspect ratio at
 * the engine's own size). Sides snap to the model's `multipleOf` within the policy bounds. A new shape is extended by
 * default on instruction engines and cropped on img2img ones.
 */
export function editOutput(active: Pick<ActiveImageEngine, 'definition' | 'sizes'>, source: Size, request: EditSizeRequest, bounds: { min: number; max: number; multiple: number }): EditOutput {
  const engine = active.definition
  const instruction = engine.editing.mode === 'instruction'
  // instruction edits encode the source in steps of 32 (TextEncodeQwenImage21 rounds every image it is given to 32)
  const multiple = Math.max(instruction ? 32 : 16, active.sizes?.multipleOf ?? bounds.multiple)
  const megapixels = engine.performance?.megapixels
  const native = active.sizes?.native
  const area = megapixels ? megapixels * 1024 * 1024 : native ? native[0] * native[1] : source.width * source.height
  const atArea = (ratio: number): Size => ({ width: Math.sqrt(area * ratio), height: Math.sqrt(area / ratio) })
  const text = request.size?.trim().toLowerCase() ?? ''
  const exact = /^(\d{2,5})\s*[x×*]\s*(\d{2,5})$/.exec(text)
  const aspect = /^(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)$/.exec(text)
  let wanted: Size
  if (!text) wanted = atArea(source.width / source.height)
  else if (text === 'same') wanted = source
  else if (exact) {
    wanted = { width: Number(exact[1]), height: Number(exact[2]) }
    for (const [label, value] of [['Width', wanted.width], ['Height', wanted.height]] as const) {
      if (value < bounds.min || value > bounds.max) throw new Error(`${label} must be between ${bounds.min} and ${bounds.max} pixels.`)
    }
  } else if (aspect && Number(aspect[1]) > 0 && Number(aspect[2]) > 0) {
    const ratio = Number(aspect[1]) / Number(aspect[2])
    if (ratio < 0.2 || ratio > 5) throw new Error(`An aspect ratio of ${aspect[1]}:${aspect[2]} is too narrow; it has to be between 1:5 and 5:1.`)
    wanted = atArea(ratio)
  } else throw new Error(`size is a size ("1920x1080"), an aspect ratio ("16:10") or "same"; "${request.size}" is none of them.`)
  const snap = (value: number) => Math.min(Math.floor(bounds.max / multiple) * multiple, Math.max(Math.ceil(bounds.min / multiple) * multiple, Math.round(value / multiple) * multiple))
  const width = snap(wanted.width)
  const height = snap(wanted.height)
  const ratio = width / height
  const sourceRatio = source.width / source.height
  if (Math.abs(ratio - sourceRatio) / sourceRatio < 0.02) return { width, height, fit: 'scale' }
  const fit = request.fit ?? (instruction ? 'extend' : 'crop')
  if (!instruction && fit !== 'crop') throw new Error(`${engine.label} edits redraw the source image, so a new shape is cut from its middle (fit "crop"); it cannot ${fit} it.`)
  if (fit !== 'extend') return { width, height, fit }
  // the whole source in the middle of the new frame at its own shape; the space around it is for the edit to fill
  const scale = Math.min(width / source.width, height / source.height)
  const placed = { width: Math.min(width, Math.round(source.width * scale)), height: Math.min(height, Math.round(source.height * scale)) }
  return { width, height, fit, place: { ...placed, x: Math.floor((width - placed.width) / 2), y: Math.floor((height - placed.height) / 2) } }
}

/**
 * The workflow parameters that give an edit its output (the edit workflows' scale, crop, extend and reframe nodes).
 * Extending gives the source's placed size; a `canvas` workflow (ActiveImageEngine.canvasWorkflows) also takes where it
 * sits and how small the blurred copy behind it starts.
 */
function outputParameters(output: EditOutput | undefined, canvas: boolean): Record<string, string | number | boolean> {
  if (!output) return {}
  const size = { width: output.width, height: output.height }
  if (output.fit === 'reframe') return { ...size, reframe: true }
  if (output.fit === 'extend' && output.place) {
    const placed = { ...size, extend: true, fit_width: output.place.width, fit_height: output.place.height }
    if (!canvas) return placed
    // the source over a strongly blurred, stretched copy of it (a far smaller copy scaled up), which the model continues
    // far more reliably than flat gray (a few-step model kept gray borders)
    return {
      ...placed, offset_x: output.place.x, offset_y: output.place.y,
      blur_width: Math.max(8, Math.round(output.width / 24)), blur_height: Math.max(8, Math.round(output.height / 24)),
    }
  }
  return { ...size, scale: true, ...(output.fit === 'crop' ? { crop: 'center' } : {}) }
}

/**
 * The model, LoRAs, VAE and text encoder a run loads. A virtual model (a Merge Exp candidate, `active.merge`) loads the model it is made on
 * and, where the workflow takes it (`withMerge`: generation and edits, not enhance), the merge recipe and the rest of its parameters.
 */
function modelParameters(active: ActiveImageEngine, engine: ImageEngine, withMerge = true): Record<string, string | number | LoraEntry[]> {
  if (!active.model.name && engine.model.required) {
    throw new Error(`No ${engine.label} ${engine.model.label.toLowerCase()} is chosen. Type /config in the agent panel to choose one (download one in Models first if none is installed).`)
  }
  return {
    ...(active.model.name ? modelFileParameters(active.merge?.base ?? active.model.name) : {}),
    ...(active.merge && withMerge ? active.merge.parameters : {}),
    loras: flattenLoras(active.loraTree),
    ...(engine.vae && active.vae ? { vae: active.vae.name } : {}),
    ...(engine.textEncoder && active.textEncoder ? { text_encoder: active.textEncoder.name } : {}),
    ...(active.uncond ? { uncond: active.uncond.name } : {}),
  }
}

/**
 * The loader parameters of a model file. A `.gguf` file loads through `UnetLoaderGGUF` (`model_gguf`), and `model` is then sent
 * empty: that drops the workflow's own UNETLoader, whose default is the INT8 file, so an absent `model` would keep it. Any
 * other file is sent as `model`, as before.
 */
function modelFileParameters(file: string): Record<string, string> {
  return file.toLowerCase().endsWith('.gguf') ? { model: '', model_gguf: file } : { model: file }
}

/**
 * How the engine runs fastest, as its workflows take it (`EnginePerformance`): ComfyUI's cast of the model while it loads
 * (`weight_dtype`) and the attention kernel (`attention`). Only what the engine sets is sent; its workflows' defaults
 * (no cast, PyTorch attention) stand otherwise. A model the engine converts runs as its copy, uncast (support.ts).
 */
function performanceParameters(engine: ImageEngine): Record<string, string> {
  const performance = engine.performance
  // MOSS-Image ships as INT8 ConvRot; Kitchen attention has garbled that combination, so it runs PyTorch attention even if a
  // saved catalog still says kitchen. The shipped catalog says pytorch too, so a fresh install and a saved one agree.
  const attention = engine.id === 'moss-image' ? 'pytorch attention' : performance?.attention === 'kitchen' ? 'comfy kitchen attention' : 'pytorch attention'
  return {
    ...(performance?.weightDtype ? { weight_dtype: performance.weightDtype } : {}),
    ...(performance?.attention || engine.id === 'moss-image' ? { attention } : {}),
  }
}

/** The run's sampling (the preset's over the workflow defaults), with clip skip (a run's own, else the choice's) as clip_layer for engines that take one. */
function sampling(active: ActiveImageEngine, engine: ImageEngine, clipSkip?: number | null): Record<string, string | number> {
  const skip = clipSkip ?? active.clipSkip
  if (clipSkip != null && !engine.clipSkip) throw new Error(`${engine.label} has no clip skip.`)
  if (skip != null && engine.clipSkip && !(Number.isInteger(skip) && skip >= 1 && skip <= engine.clipSkip.max)) throw new Error(`Clip skip is 1–${engine.clipSkip.max}.`)
  return { ...active.sampling, ...(engine.clipSkip && skip != null ? { clip_layer: -skip } : {}) }
}

/**
 * The run's sampling recipe applied to a workflow (`recipeKind`). Steps, sampler and cfg come from the effective recipe
 * (src/lib/image-inference/recipe.ts), a turbo LoRA's strength is forced to the one it needs, and `recipe_basis` records which
 * level produced it (never sent to the workflow). A workflow that declares `sigmas` gets `sigmas`, the recipe's exact step
 * schedule at this size (6 decimals), or the named `scheduler` it names, and fails without a recipe: no schedule is ever
 * substituted. A named-scheduler workflow (SDXL, FLUX.1 [dev], Krea 2) never fails for lack of one: it takes what the recipe
 * sets (`recipeSampling`) and keeps the preset's and its own defaults for the rest; a recipe whose schedule is a step pattern
 * leaves its scheduler as it is, and the recorded basis says so. null for a workflow that takes neither, which keeps its own path.
 * An SDXL checkpoint's family rules (recipe.ts `rules`) add `sd3_shift` (a flow-matching one), `rescale_cfg` (a v-prediction one) and,
 * for a v-prediction checkpoint whose header lacks the keys, `v_prediction` with `zsnr`.
 */
function recipeParameters(
  active: ActiveImageEngine, engine: ImageEngine, workflow: string, size: { width: number; height: number } | undefined,
  own: StepSources,
): Record<string, string | number | boolean | LoraEntry[]> | null {
  const kind = recipeKind(active, workflow)
  if (!kind) return null
  const recipe = resolveRecipe(active, own)
  // a leading LoRA with a strength of its own runs at exactly that strength; one without keeps the one chosen
  const loras = flattenLoras(active.loraTree).map((entry) => recipe.turbo?.name === entry.name && recipe.turbo.strength != null ? { ...entry, strength: recipe.turbo.strength } : entry)
  const { kept, ...sampling } = recipeSampling(active, recipe, kind)
  // a named scheduler (the setup's, a recipe's) wins over an exact step schedule; the warnings are recorded, never submitted
  const named = (parameters: Record<string, string | number | boolean | LoraEntry[]>) => {
    const { sigmas: _sigmas, ...rest } = parameters
    return {
      ...(recipe.scheduler ? { ...rest, scheduler: recipe.scheduler } : parameters),
      ...(recipe.warnings.length ? { recipe_warnings: recipe.warnings.join('; ') } : {}),
    }
  }
  const said = kept ? `${recipe.basis} (scheduler ${kept} kept: the recipe's schedule is a step pattern, not a named scheduler)` : recipe.basis
  const basis = [said, recipe.rules].filter((part): part is string => part !== null).join('; ')
  if (kind === 'scheduler') return named({
    ...(recipe.steps != null ? { steps: recipe.steps } : {}), loras, recipe_basis: basis, ...sampling,
    ...(recipe.shift != null ? { sd3_shift: recipe.shift } : {}),
    ...(recipe.rescale != null ? { rescale_cfg: recipe.rescale } : {}),
    ...(recipe.discrete ? { v_prediction: true, zsnr: recipe.discrete.zsnr } : {}),
  })
  // a model with no recipe of its own runs on the workflow's own sampling (the user chose the model; the run never refuses it)
  const schedule = recipe.schedule ?? { kind: 'scheduler' as const, scheduler: typeof active.sampling.scheduler === 'string' && active.sampling.scheduler ? active.sampling.scheduler : 'simple' }
  const steps = recipe.steps ?? own.fallbackSteps ?? FALLBACK_STEPS
  const common = { steps, loras, recipe_basis: recipe.schedule ? basis : `${basis}; no recipe is known for the model, so the workflow's own sampling runs`, ...sampling }
  // a named scheduler (what a model's own examples used, e.g. a merge sampled with "simple") runs as ComfyUI computes it
  if (recipe.scheduler) return named(common)
  if (schedule.kind === 'scheduler') return named({ ...common, scheduler: schedule.scheduler })
  if (!size) throw new Error('This run needs the size of its image to plan its step schedule.')
  return named({ ...common, sigmas: sigmasFor(schedule, steps, size.width, size.height).map((value) => value.toFixed(6)).join(',') })
}

/** Steps a run takes when nothing (the model, the preset, the workflow) says how many. */
const FALLBACK_STEPS = 25

function compose(active: ActiveImageEngine, engine: ImageEngine, prompt: string, negative?: string) {
  const composed = composePrompt(active.preset, { prompt, negative }, { triggerWords: active.loras.flatMap((lora) => lora.triggerWords), guidance: engine.guidance })
  return { prompt: composed.prompt, ...(engine.guidance ? { negative: composed.negative } : {}) }
}

/**
 * The negative prompt a run sends, on every workflow that declares a `negative` parameter (`negativeWorkflows`; without the list,
 * the engines with guidance): the run's own negative (composed with the preset's negative tags), else the recipe's (the setup's
 * Negative prompt, else the model's or LoRA's recommended one), else the preset's negative tags. A workflow whose guidance node
 * runs only when `negative` is present (`_when: negative`, which tests presence alone) is sent a single space when cfg is above 1
 * and the negative is empty, so CFG still applies. A workflow that declares none gets none.
 */
function withNegative(
  active: ActiveImageEngine, workflow: string, parameters: Record<string, string | number | boolean | LoraEntry[]>, own: string | undefined, recipeNegative: string | null,
): Record<string, string | number | boolean | LoraEntry[]> {
  const { negative: _sent, ...rest } = parameters
  const declares = active.negativeWorkflows ? active.negativeWorkflows.includes(workflow) : active.definition.guidance
  if (!declares) return rest
  const tags = (negative?: string) => composePrompt(active.preset, { prompt: '', negative }, { triggerWords: [], guidance: true }).negative
  const negative = own?.trim() ? tags(own) : recipeNegative?.trim() ? recipeNegative.trim() : tags()
  const cfg = typeof rest.cfg === 'number' ? rest.cfg : typeof active.sampling.cfg === 'number' ? active.sampling.cfg : null
  return { ...rest, negative: negative || (cfg != null && cfg > 1 ? ' ' : '') }
}

/** "BREAK" in a prompt: the end of one chunk the text encoder reads on its own (A1111's syntax). */
const BREAK = /\bBREAK\b/

/**
 * A workflow that encodes BREAK chunk by chunk (`breakWorkflows`: SDXL's, through Impact Pack's wildcard encoder; core
 * CLIPTextEncode reads BREAK as a word) is told which of its texts hold one: `prompt_breaks` for the prompt it is sent,
 * `negative_breaks` for the negative. Other workflows get neither.
 */
function withBreaks(active: ActiveImageEngine, workflow: string, parameters: Record<string, string | number | boolean | LoraEntry[]>): Record<string, string | number | boolean | LoraEntry[]> {
  if (!active.breakWorkflows?.includes(workflow)) return parameters
  return {
    ...parameters,
    ...(typeof parameters.prompt === 'string' && BREAK.test(parameters.prompt) ? { prompt_breaks: true } : {}),
    ...(typeof parameters.negative === 'string' && BREAK.test(parameters.negative) ? { negative_breaks: true } : {}),
  }
}

/**
 * The prompt a run sends, refused when it is longer than the engine's text encoder reads (`promptTokens`): the agent that
 * wrote it gets the reason and compresses it; nothing is ever cut.
 */
function withinPromptCap(engine: ImageEngine, prompt: string): string {
  const problem = promptCapProblem(prompt, engine.promptTokens, engine.label)
  if (problem) throw new Error(problem)
  return prompt
}

/**
 * A layout run's prompt and workflow parameters, or null when the run has no layout: the composed caption (quality words and so on
 * already in it) and its elements in the engine's own format, refused when the engine cannot place things by boxes, the layout is
 * wrong, or the composed prompt passes the engine's token cap.
 */
function layoutRun(engine: ImageEngine, caption: string, layout: LayoutElement[] | null | undefined, size: Size, edit: boolean): { prompt: string; params: Record<string, string | number | boolean> } | null {
  if (!layout?.length) return null
  const spec = engine.layout
  if (!spec) throw new Error(`${engine.label} cannot place things by boxes.`)
  if (edit && !spec.edits) throw new Error(`${engine.label} cannot place things by boxes in an edit.`)
  const problem = layoutProblem(spec.format, caption, layout, { edit, maxBoxes: spec.maxBoxes })
  if (problem) throw new Error(problem)
  const prompt = composeLayout(spec.format, caption, layout, size, edit)
  const tokens = layoutTokens(prompt)
  if (engine.promptTokens && tokens > engine.promptTokens) {
    throw new Error(`Over the cap: this layout prompt is about ${tokens} tokens and ${engine.label} reads at most ${engine.promptTokens}. Shorten the caption or the element descriptions and send it again. Nothing was made.`)
  }
  return { prompt, params: spec.params ?? {} }
}

/** The exact prompt a run with this inference sends for this text. */
export function runPrompt(active: ActiveImageInference, prompt: string): string {
  return compose(active, active.definition, prompt).prompt
}

/**
 * The step count a generation with this inference runs with: the recipe's (the run's own steps, /config Steps, a leading
 * LoRA's, the model's recipe, the preset, an owner's own Steps setting (a hero's), the engine workflow's default (FLUX.1 [dev]
 * and SDXL 28, Qwen-Image 40), and only when the workflow declares none an image session's engine-agnostic default), which every
 * generation workflow of the choice takes (`recipeKind`); a workflow with neither kind of recipe keeps the same order without
 * the model's. The one answer the gallery header and the agents' State show; planGeneration sends the same.
 */
export function runSteps(active: ActiveImageInference, own: StepSources): number | null {
  return recipeKind(active, active.definition.workflows.generate)
    ? resolveRecipe(active, own).steps
    : own.steps ?? active.steps ?? own.defaultSteps ?? active.workflowSteps ?? own.fallbackSteps ?? null
}

/** The setup's workflow parameters this engine declares (lib/picture-setup `registerSetupParams`): others are not sent. */
function setupParameters(active: ActiveImageEngine, engine: ImageEngine): Record<string, string | number | boolean> {
  if (!active.params) return {}
  const declared = new Set(setupParamsFor(engine.id).map((def) => def.name))
  return Object.fromEntries(Object.entries(active.params).filter(([name]) => declared.has(name) && name !== 'krea_pose_model' && name !== 'krea_pose_json' && name !== 'krea_pose_strength'))
}

export function planGeneration(active: ActiveImageInference, input: GenerationInput): PlannedRun {
  const engine = active.definition
  if (!input.prompt.trim()) throw new Error('Write a prompt before generating.')
  const composed = compose(active, engine, input.prompt, input.negative)
  const laid = layoutRun(engine, composed.prompt, input.layout, { width: input.width, height: input.height }, false)
  const text = laid ? { ...composed, prompt: laid.prompt } : composed
  if (!laid) withinPromptCap(engine, text.prompt)
  const own: StepSources = { steps: input.steps, defaultSteps: input.defaultSteps, fallbackSteps: input.fallbackSteps }
  const recipe = recipeParameters(active, engine, engine.workflows.generate, input, own)
  const steps = runSteps(active, own)
  if (steps == null) throw new Error('A generation needs a step count.')
  // The second pass: the picture is drawn at width × height (the model's own size) with the first pass's sampling (its recipe's
  // too), then enlarged to `output` and redrawn lightly with the same sampler, scheduler, cfg and seed (the `refine_*`
  // parameters); its upscaler is decided from the checkpoint. The face pass (the `face_*` parameters) redraws each face of the
  // result the same way, at the first pass's steps unless it sets its own. A detail pass asked for (the `detail_*` parameters)
  // redraws one body region last, from its own prompt composed like the prompt.
  const refine = active.refine ?? null
  const face = active.face ?? null
  const detail = input.detail ? resolveDetail(engine.detail, input.detail, engine.label, input.detailBounds) : null
  const detailPrompt = detail ? withinPromptCap(engine, compose(active, engine, input.detail!.prompt).prompt) : ''
  const output = outputSize({ width: input.width, height: input.height }, refine, input.bounds)
  let control = input.control
  if ((!control || control.type === 'pose') && engine.id === 'krea2' && active.params?.krea_pose_model === 'adhit') {
    let pose: unknown
    try { pose = JSON.parse(String(active.params.krea_pose_json ?? '')) } catch { throw new Error('Enter valid Krea pose JSON in image setup.') }
    const parsed = v.safeParse(poseJsonSchema, pose)
    if (!parsed.success) throw new Error('Krea pose JSON needs canvas_width, canvas_height and people[].pose_keypoints_2d.')
    control = { type: 'pose', poseModel: 'adhit', source: { kind: 'pose', pose: parsed.output }, strength: typeof active.params.krea_pose_strength === 'number' ? active.params.krea_pose_strength : 1, start: 0, end: 1 }
  }
  if (control?.poseModel === 'adhit') {
    if (flattenLoras(active.loraTree).length) throw new Error('Adhit pose does not support style LoRAs. Remove the LoRA stack in /config to use it.')
    if (active.merge || (active.model.name && active.model.name !== 'krea2/krea2_turbo_int8_convrot.safetensors')) throw new Error('Adhit pose uses its own Turbo model. Clear the selected model in /config to use it.')
    if ((active.configSteps != null && active.configSteps !== 8) || (input.steps != null && input.steps !== 8)) throw new Error('Adhit pose requires exactly 8 steps. Clear Steps or set it to 8.')
    const overrides = [active.configSampler && 'sampler', active.configScheduler && 'scheduler', active.configCfg != null && 'CFG', active.configNegative && 'negative prompt', input.negative?.trim() && 'request negative prompt', active.configVae && 'VAE', active.textEncoder && 'text encoder'].filter(Boolean)
    if (overrides.length) throw new Error(`Adhit pose uses its own sampler, guidance, text encoder and VAE. Clear these overrides: ${overrides.join(', ')}.`)
  }
  const workflow = control ? controlWorkflow(engine, control, false) : engine.workflows.generate
  return {
    workflow, prompt: text.prompt,
    parameters: withBreaks(active, workflow, withNegative(active, workflow, {
      ...modelParameters(active, engine), ...performanceParameters(engine), ...setupParameters(active, engine), ...sampling(active, engine, input.clipSkip), ...text, width: input.width, height: input.height, steps: steps!, seed: input.seed, ...recipe, ...(laid?.params ?? {}),
      ...(refine ? refineParameters(refine, output, steps, modelLookOf(active)) : {}), ...(face ? faceParameters(face, steps) : {}), ...(control ? controlParameters(engine, control) : {}),
      ...(detail ? { ...detailParameters(detail, detailPrompt, engine.control?.model), detail_steps: detail.steps ?? steps } : {}),
    }, input.negative, resolveRecipe(active, own).negative)),
  }
}

/**
 * A detail redraw of a picture already made (the engine's `detail.workflow`): one body region of it is redrawn by the generation
 * choice's model, LoRAs and sampling from the region's own prompt, as a generation's detail pass does (detail.ts); the rest of the
 * picture and its size stay. The picture (`image`) and a reference (`detail_reference`) travel with the run; the caller adds them.
 */
export type DetailRedrawInput = { detail: DetailRequest; seed: number; negative?: string; clipSkip?: number | null; bounds?: DetailBounds }

export function planDetail(active: ActiveImageInference, input: DetailRedrawInput): PlannedRun {
  const engine = active.definition
  const detail = resolveDetail(engine.detail, input.detail, engine.label, input.bounds)
  const workflow = engine.detail!.workflow
  const prompt = withinPromptCap(engine, compose(active, engine, input.detail.prompt).prompt)
  const steps = runSteps(active, {})
  if (steps == null) throw new Error('A detail redraw needs a step count.')
  return {
    workflow, prompt,
    parameters: withBreaks(active, workflow, withNegative(active, workflow, {
      ...modelParameters(active, engine), ...performanceParameters(engine), ...setupParameters(active, engine), ...sampling(active, engine, input.clipSkip), seed: input.seed, ...recipeParameters(active, engine, workflow, undefined, {}),
      ...detailParameters(detail, prompt, engine.control?.model), steps: detail.steps ?? steps,
    }, input.negative, resolveRecipe(active).negative)),
  }
}

/**
 * Edits run on the inference's edit choice (`active.edit`), which may be another engine than generation's. `size`: the
 * source image's size, which the edit keeps unless `output` (editOutput) gives it another size or shape; either is
 * needed to plan a step schedule.
 */
export function planEdit(inference: ActiveImageInference, input: ImageEditInput & { seed: number; size?: Size; output?: EditOutput; negative?: string }): PlannedRun {
  const active = inference.edit
  const engine = active.definition
  const editing = engine.editing
  const editWorkflow = engine.workflows.edit
  if (!editWorkflow || editing.mode === 'none') throw new Error(`${engine.label} takes no edits.`)
  if (input.mode !== editing.mode) {
    throw new Error(editing.mode === 'img2img'
      ? `${engine.label} edits re-draw the image from a full prompt with a denoise strength; it does not follow instructions.`
      : `${engine.label} edits follow a written instruction.`)
  }
  // The instruction edits sample on the source image's own size rounded to multiples of 32 (their encoder runs with
  // resolution 0, TextEncodeQwenImage21), so the step schedule is planned for that size, not the size it was made at;
  // an edit given its own output samples at that size.
  const sampled = input.output ? { width: input.output.width, height: input.output.height }
    : input.size && { width: Math.max(32, Math.round(input.size.width / 32) * 32), height: Math.max(32, Math.round(input.size.height / 32) * 32) }
  if (input.mode === 'instruction' && editing.mode === 'instruction') {
    if (!input.instruction.trim()) throw new Error('Describe the edit first.')
    if (input.keepFrame && !editing.keepFrameWorkflow) throw new Error(`${engine.label} has no frame-locked edit.`)
    if (input.keepFrame && input.output && input.output.fit !== 'scale') throw new Error('keep_frame keeps the source\'s frame, so it cannot change its shape; edit without it for a new shape.')
    // extending the picture to a new shape leaves space around it: the engine's own words have it filled, whatever the instruction says
    const extend = input.output?.fit === 'extend' ? active.text.editing.extend.trim() : ''
    const composed = compose(active, engine, extend ? `${input.instruction.trim()} ${extend}` : input.instruction, input.negative)
    const laid = layoutRun(engine, composed.prompt, input.layout, input.output ?? input.size ?? { width: 1000, height: 1000 }, true)
    const text = laid ? { ...composed, prompt: laid.prompt } : composed
    if (!laid) withinPromptCap(engine, text.prompt)
    if (input.control && input.keepFrame) throw new Error('keep_frame edits take no control; edit without keep_frame to use control.')
    const workflow = input.keepFrame ? editing.keepFrameWorkflow! : editWorkflow
    const run = input.control ? controlWorkflow(engine, input.control, true) : workflow
    return {
      workflow: run, prompt: text.prompt,
      parameters: withBreaks(active, run, withNegative(active, run, { ...modelParameters(active, engine), ...performanceParameters(engine), ...setupParameters(active, engine), ...sampling(active, engine), ...(active.steps ? { steps: active.steps } : {}), ...text, seed: input.seed, ...outputParameters(input.output, !!active.canvasWorkflows?.includes(workflow)), ...recipeParameters(active, engine, workflow, sampled, {}), ...(laid?.params ?? {}), ...(input.control ? controlParameters(engine, input.control) : {}) }, input.negative, resolveRecipe(active).negative)),
    }
  }
  if (input.mode !== 'img2img' || editing.mode !== 'img2img') throw new Error('Unsupported edit.')
  if (!input.prompt.trim()) throw new Error('Write the prompt for the edited image first.')
  const { min, max } = editing.denoise
  if (!(input.denoise >= min && input.denoise <= max)) throw new Error(`denoise must be between ${min} and ${max}.`)
  if (input.output && input.output.fit !== 'scale' && input.output.fit !== 'crop') throw new Error(`${engine.label} edits redraw the source image; a new shape can only be cut from its middle.`)
  const text = compose(active, engine, input.prompt, input.negative)
  withinPromptCap(engine, text.prompt)
  const run = input.control ? controlWorkflow(engine, input.control, true) : editWorkflow
  return {
    workflow: run, prompt: text.prompt,
    parameters: withBreaks(active, run, withNegative(active, run, { ...modelParameters(active, engine), ...performanceParameters(engine), ...setupParameters(active, engine), ...sampling(active, engine, input.clipSkip), ...(active.steps ? { steps: active.steps } : {}), ...text, denoise: input.denoise, seed: input.seed, ...outputParameters(input.output, false), ...recipeParameters(active, engine, editWorkflow, input.output ?? input.size, {}), ...(input.control ? controlParameters(engine, input.control) : {}) }, input.negative, resolveRecipe(active).negative)),
  }
}

/**
 * Image Edit's enhance: the engine's upscale-and-redraw workflow (`workflows.enhance`) on the generation choice's model.
 * A model upscaler enlarges the picture to `width` x `height` (`crop`: cut to that shape from the middle, else the box
 * already has the picture's shape), then the engine redraws fine detail at `strength` as the denoise. The redraw is
 * skipped (`refine` false: the scaled picture is the output) for a strength of 0. Above `refineMegapixels` it happens at
 * the largest size within that cap with the target's shape (`refine_width`/`refine_height`), then `second_pass` upscales
 * the redraw again and scales it to the target. Never applies the choice's LoRAs: enhancing keeps the picture as it is.
 */
export type EnhanceInput = { width: number; height: number; crop: boolean; strength: number; prompt?: string; steps: number; seed: number; refineMegapixels: number; upscaler?: string }

/** The largest size within `megapixels` that has the target's shape, sides in steps of 32 (what Qwen encodes in). */
export function refineSize(width: number, height: number, megapixels: number): { width: number; height: number } {
  const scale = Math.min(1, Math.sqrt(megapixels * 1e6 / (width * height)))
  const side = (value: number) => Math.max(64, Math.floor(value * scale / 32) * 32)
  return { width: side(width), height: side(height) }
}

export function planEnhance(inference: ActiveImageInference, input: EnhanceInput): PlannedRun {
  const engine = inference.definition
  const workflow = engine.workflows.enhance
  if (!workflow) throw new Error(`${engine.label} has no enhance workflow.`)
  if (!(input.strength >= 0 && input.strength <= 1)) throw new Error('Strength is between 0 and 1.')
  const refine = input.strength > 0
  // a target above the cap is redrawn at the largest size within it, then upscaled again to the target
  const secondPass = refine && input.width * input.height / 1e6 > input.refineMegapixels
  const redraw = secondPass ? refineSize(input.width, input.height, input.refineMegapixels) : { width: input.width, height: input.height }
  const prompt = withinPromptCap(engine, input.prompt?.trim() ?? '')
  const size = {
    width: input.width, height: input.height, refine_width: redraw.width, refine_height: redraw.height,
    ...(input.crop ? { crop: 'center' } : {}), ...(input.upscaler ? { upscaler: input.upscaler } : {}),
  }
  // the redraw's model and sampling are only sent while it happens; without it nothing but the upscaler loads
  if (!refine) return { workflow, prompt, parameters: { ...size, refine: false, seed: input.seed } }
  const scheduler = resolveRecipe({ ...inference, loras: [] }).schedule // no LoRAs run, so none leads the recipe
  return {
    workflow, prompt,
    parameters: {
      ...modelParameters(inference, engine, false), ...performanceParameters(engine), loras: [],
      ...size, refine: true, second_pass: secondPass, denoise: input.strength, ...(prompt ? { prompt } : {}), steps: input.steps, seed: input.seed,
      sampler: 'euler', scheduler: scheduler?.kind === 'scheduler' ? scheduler.scheduler : 'simple',
    },
  }
}

export type KandinskyEnhanceInput = { width: number; height: number; crop: boolean; strength: number; sourceWidth: number; sourceHeight: number }

/** Plan a standalone Kandinsky ImageSR 2.0 diffusion super-resolution enhance pass (x1/x2/x4, creativity 0..8). */
export function planKandinskyEnhance(input: KandinskyEnhanceInput): PlannedRun {
  const ratio = Math.max(input.width / Math.max(1, input.sourceWidth), input.height / Math.max(1, input.sourceHeight))
  const scale = ratio <= 1 ? 'x1' : ratio <= 2 ? 'x2' : 'x4'
  const creativity = Math.round(Math.min(1, Math.max(0, input.strength)) * 8)
  return {
    workflow: KANDINSKY_IMAGESR_WORKFLOW,
    prompt: '',
    parameters: {
      scale,
      creativity,
      width: input.width,
      height: input.height,
      crop: input.crop ? 'center' : 'disabled',
    },
  }
}

/** Plain scaling to a size (`image-resize`, no model); `crop` cuts the target's shape from the middle instead of stretching. */
export function planResize(input: { width: number; height: number; crop: boolean }): PlannedRun {
  return { workflow: 'image-resize', prompt: '', parameters: { width: input.width, height: input.height, ...(input.crop ? { crop: 'center' } : {}) } }
}

/** Whether the inference's edits can take a second, reference image. */
export function editsTakeReferences(active: ActiveImageInference): boolean {
  const editing = active.edit.definition.editing
  return editing.mode === 'instruction' && editing.references
}

/** How a recorded edit was made, from its workflow and parameters. */
export type EditSummary = { mode: 'instruction'; keepFrame: boolean } | { mode: 'img2img'; denoise: number | null }

export function summarizeEdit(workflow: string, parameters: RunParameters, catalog: import('../catalog/schema').AppCatalog): EditSummary {
  const engine = engineRegistry(catalog).forWorkflow(workflow)
  if (engine?.editing.mode === 'img2img') return { mode: 'img2img', denoise: typeof parameters.denoise === 'number' ? parameters.denoise : null }
  return { mode: 'instruction', keepFrame: engine?.editing.mode === 'instruction' && engine.editing.keepFrameWorkflow === workflow }
}

/** A few words for history lists. */
export function editLabel(summary: EditSummary): string {
  if (summary.mode === 'img2img') return summary.denoise === null ? 're-drawn' : `re-drawn · denoise ${summary.denoise}`
  return summary.keepFrame ? 'keep framing' : 'free edit'
}
