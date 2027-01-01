import { inferenceProblem, type ActiveImageEngine, type ActiveImageInference } from '~/lib/image-inference/config'
import { CONTROL_DEFAULTS, type ImageControl } from '~/lib/image-inference/control'
import { controlNotes, withoutControlNotes } from '~/lib/image-inference/control-plan'
import type { LoraEntry, RunParameters } from '~/lib/image-inference/loras'
import { editOutput, editsTakeReferences, planEdit, planEnhance, planGeneration } from '~/lib/image-inference/plan'
import { joinPromptParts } from '~/lib/image-inference/prompt'
import { recipeNotes, withoutRecipeNotes } from '~/lib/image-inference/recipe'
import { UPSCALER_FILES, UPSCALER_STAGE } from '~/lib/image-inference/refine'
import type { AppPolicies } from '~/lib/policies/schema'
import type { WorkflowValue } from '~/server/comfy/workflows'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import { enhanceBox, generationSize, type Bounds, type Size } from './size'
import type { EditJob, EnhanceJob, GenerateJob, PictureControl, PictureInput, PictureResult } from './types'

/**
 * Planning a picture run (pure): the resolved inference and the caller's job in, the workflow, its parameters, the pictures it
 * is sent and the stages it needs out. Everything goes through the shared planners (`planGeneration`, `planEdit`,
 * `planEnhance`: the sampling recipe, the LoRA tree, the second and face passes, the control workflow), so a picture made
 * here runs exactly as one made in Image › Make or Image › Edit would.
 */

/** Reference pictures an instruction edit takes besides the picture it edits (the encoder's 16 images: the source and 15 references). */
export const MAX_REFERENCES = 15
/** Reference pictures an engine's keyframe workflow draws a new composition with (Krea 2's takes three). */
export const KEYFRAME_REFERENCES = 3

/** The workflow's picture inputs for the edit workflows: `image`, then `reference` … `reference_15`. */
const EDIT_IMAGES = ['image', 'reference', 'reference_2', 'reference_3', 'reference_4', 'reference_5', 'reference_6', 'reference_7', 'reference_8', 'reference_9', 'reference_10', 'reference_11', 'reference_12', 'reference_13', 'reference_14', 'reference_15'] as const

/** What the planners need of the app's policies. */
export type PlanContext = { bounds: Bounds; enhance: { steps: number; refineMegapixels: number; maxEdge: number } }

export function planContextOf(policies: AppPolicies): PlanContext {
  const { steps, refineMegapixels, maxEdge } = policies.edit.enhance
  return { bounds: policies.images.dimensions, enhance: { steps, refineMegapixels, maxEdge } }
}

/** A run ready to go, but for the pictures' working sizes: its workflow, parameters, pictures and files. */
export type Prepared = {
  kind: PictureResult['kind']
  engine: string
  workflow: string
  prompt: string
  seed: number
  /** The planned parameters with the run's notes: recorded in full, sent without the notes. */
  parameters: Record<string, string | number | boolean | LoraEntry[]>
  /** Workflow parameters the caller set as given (checked against the workflow's declared ones before the run). */
  extras: Record<string, string | number | boolean>
  /** The pictures by the workflow parameter that takes them. */
  images: Record<string, PictureInput>
  /** The size the run works at: the pictures it is sent are scaled down to still cover it. */
  cover: Size | null
  models: { role: string; name: string }[]
  /** Stages of `models/comfyui.json` fetched before the run (a move's LoRA, the upscaler), with what their download is called. */
  stages: string[]
  stageLabel: string
  /** False when the run loads nothing of the engine's (an enhance with no redraw loads only its upscaler). */
  engineFiles: boolean
  /** A region redraw: white is redrawn. */
  mask: PictureInput | null
}

function modelsOf(choice: Pick<ActiveImageEngine, 'model' | 'vae' | 'textEncoder'>): { role: string; name: string }[] {
  return [
    ...(choice.model.name ? [{ role: 'model', name: choice.model.name }] : []),
    ...(choice.vae ? [{ role: 'vae', name: choice.vae.name }] : []),
    ...(choice.textEncoder ? [{ role: 'text-encoder', name: choice.textEncoder.name }] : []),
  ]
}

const lorasOf = (value: unknown): LoraEntry[] => Array.isArray(value) ? value as LoraEntry[] : []

/** A request's control as the planners take it, with the picture it brings. */
function controlOf(control: PictureControl | null | undefined): { control?: ImageControl; picture?: PictureInput; picture2?: PictureInput } {
  if (!control) return {}
  const second = control.second
  const shared = {
    type: control.type, strength: control.strength ?? CONTROL_DEFAULTS.strength, start: control.start ?? CONTROL_DEFAULTS.start, end: control.end ?? CONTROL_DEFAULTS.end,
    ...control.poseModel ? { poseModel: control.poseModel } : {},
    ...(second ? { second: { type: second.type, preprocess: second.preprocess, strength: second.strength ?? CONTROL_DEFAULTS.strength, start: second.start ?? CONTROL_DEFAULTS.start, end: second.end ?? CONTROL_DEFAULTS.end } } : {}),
  }
  const picture2 = second?.picture
  if ('pose' in control) return { control: { ...shared, source: { kind: 'pose', pose: control.pose } }, picture2 }
  return { control: { ...shared, source: { kind: 'image', preprocess: control.preprocess } }, picture: control.picture, picture2 }
}

/** Parameters that have a field of their own: setting them as an extra would run something the record does not say. */
const RESERVED = new Set(['prompt', 'negative', 'seed', 'steps', 'width', 'height', 'model', 'loras'])

/** The extras a generation sets on the workflow: plain values only, none empty, none that has its own field. */
export function extrasOf(extras: Record<string, unknown> | null | undefined): Record<string, string | number | boolean> {
  const out: Record<string, string | number | boolean> = {}
  for (const [name, value] of Object.entries(extras ?? {})) {
    if (value === null || value === undefined || value === '') continue
    if (RESERVED.has(name)) throw new Error(`"${name}" has a field of its own: set it there, not in the engine extras.`)
    if (typeof value !== 'string' && typeof value !== 'number' && typeof value !== 'boolean') throw new Error(`The extra "${name}" is not a text, a number or a yes/no value.`)
    out[name] = value
  }
  return out
}

/** A new picture from words: any engine, with its size, passes, ControlNet and (Krea 2) reference pictures. */
export function planGenerate(inference: ActiveImageInference, job: GenerateJob, context: PlanContext): Prepared {
  const engine = inference.definition
  const problem = inferenceProblem(inference)
  if (problem) throw new Error(problem.reason)
  const size = generationSize(inference, job, context.bounds)
  const prompt = job.more?.length ? joinPromptParts([job.prompt, ...job.more], inference.preset.style) : job.prompt
  const { control, picture, picture2 } = controlOf(job.control)
  const references = job.references ?? []
  if (references.length) {
    if (!engine.workflows.keyframe) throw new Error(`${engine.label} draws from words alone and takes no reference pictures. Put pictures together in Compose, which edits with ${inference.edit.definition.label}.`)
    if (references.length > KEYFRAME_REFERENCES) throw new Error(`${engine.label} draws with at most ${KEYFRAME_REFERENCES} reference pictures; ${references.length} were given.`)
    if (control) throw new Error('A ControlNet guide and reference pictures cannot be combined in one generation: use one of them.')
  }
  const planned = planGeneration(inference, {
    prompt, negative: job.negative, width: size.width, height: size.height, seed: job.seed, steps: job.steps ?? undefined,
    clipSkip: job.clipSkip, control, bounds: context.bounds, layout: job.layout,
  })
  const images: Record<string, PictureInput> = {}
  if (picture) images.control_image = picture
  if (picture2) images.control_image_2 = picture2
  references.forEach((reference, index) => { images[`ref_${index + 1}`] = reference })
  return {
    kind: 'generate', engine: engine.id, workflow: references.length ? engine.workflows.keyframe! : planned.workflow, prompt: planned.prompt, seed: job.seed,
    parameters: planned.parameters, extras: extrasOf(job.extras), images, cover: size, models: modelsOf(inference), stages: [], stageLabel: engine.label, engineFiles: true, mask: null,
  }
}

/**
 * An edit on the edit engine. An instruction engine (Qwen-Image 2.1 Edit): references as image 2…, the consistency workflow, a
 * ControlNet guide, a layout, a region redraw. An img2img engine: the picture redrawn from `instruction` as the whole prompt at a
 * denoise, with none of the instruction extras.
 */
export function planEditRun(inference: ActiveImageInference, job: EditJob, context: PlanContext): Prepared {
  const choice = inference.edit
  const engine = choice.definition
  const editing = engine.editing
  if (editing.mode === 'none') throw new Error(`${engine.label} takes no edits.`)
  if (editing.mode === 'img2img') {
    if (job.references?.length) throw new Error(`${engine.label} edits redraw the picture from a prompt, so they take no reference pictures.`)
    if (job.control) throw new Error(`${engine.label} edits redraw the picture from a prompt, so they take no ControlNet guide.`)
    if (job.keepIdentity) throw new Error(`${engine.label} edits redraw the picture from a prompt, so they have no keep-identity edit.`)
    if (job.layout?.length) throw new Error(`${engine.label} edits redraw the picture from a prompt, so they cannot place things by boxes.`)
  }
  const problem = inferenceProblem(inference, true)
  if (problem) throw new Error(problem.reason)
  const references = job.references ?? []
  if (references.length > MAX_REFERENCES) throw new Error(`An edit takes at most ${MAX_REFERENCES} reference pictures; ${references.length} were given.`)
  if (references.length && !editsTakeReferences(inference)) throw new Error(`${engine.label} edits take no reference pictures.`)
  if (!isCompletePng(job.image.bytes)) throw new Error('Edits work on PNG pictures; this one is not.')
  const source = pngSize(job.image.bytes)
  // a region redraw keeps the picture's own size, so the original and the result lie on the same pixels
  const size = job.size ?? (job.mask ? `${source.width}x${source.height}` : undefined)
  const sized = editOutput(choice, source, { size, fit: job.fit }, context.bounds)
  // a reframe is a new composition even when it has the picture's own shape (`editOutput` would call that a plain scale)
  const output = job.fit === 'reframe' ? { ...sized, fit: 'reframe' as const, place: undefined } : sized
  const { control, picture, picture2 } = controlOf(job.control)
  const planned = planEdit(inference, editing.mode === 'img2img'
    ? { mode: 'img2img', prompt: job.instruction, negative: job.negative ?? undefined, denoise: Math.min(editing.denoise.max, Math.max(editing.denoise.min, job.denoise ?? editing.denoise.default)), seed: job.seed, size: source, output }
    : { mode: 'instruction', instruction: job.instruction, keepFrame: job.keepIdentity === true, seed: job.seed, size: source, output, layout: job.layout, ...(control ? { control } : {}) })
  // a move's LoRAs come after the edit look's own
  const loras = [...lorasOf(planned.parameters.loras), ...job.addLoras ?? []]
  const images: Record<string, PictureInput> = { image: job.image }
  references.forEach((reference, index) => { images[EDIT_IMAGES[index + 1]!] = reference })
  if (picture) images.control_image = picture
  if (picture2) images.control_image_2 = picture2
  // an engine that redraws a mask's region itself takes the mask as a picture (the kept region stays exact either way)
  const native = job.mask && editing.mode === 'instruction' && editing.maskWorkflow && !references.length && !picture && !job.layout?.length && !job.keepIdentity
    ? editing.maskWorkflow : null
  if (native) images.mask = job.mask!
  return {
    kind: job.mask ? 'redraw' : job.as ?? 'edit', engine: engine.id, workflow: native ?? planned.workflow, prompt: planned.prompt, seed: job.seed,
    parameters: { ...planned.parameters, loras }, extras: extrasOf(job.extras), images, cover: output.place ?? output, models: modelsOf(choice), stages: job.stages ?? [], stageLabel: `${engine.label} move`,
    engineFiles: true, mask: job.mask ?? null,
  }
}

/** The engine's upscale-and-redraw of a picture (Image Edit's enhance): a model upscaler, then a light redraw of fine detail. */
export function planEnhanceRun(inference: ActiveImageInference, job: EnhanceJob, context: PlanContext): Prepared {
  if (!isCompletePng(job.image.bytes)) throw new Error('Enhancing works on PNG pictures; this one is not.')
  const source = pngSize(job.image.bytes)
  const box = enhanceBox(job.size, source, { min: 64, max: context.enhance.maxEdge, multiple: 32 })
  const planned = planEnhance(inference, {
    ...box, strength: job.strength, prompt: job.prompt, steps: context.enhance.steps, seed: job.seed, refineMegapixels: context.enhance.refineMegapixels,
    upscaler: UPSCALER_FILES[job.upscaler ?? 'photo'],
  })
  const redraw = planned.parameters.refine !== false
  if (redraw) {
    // the redraw runs the engine's model: refused when the choice cannot run it
    const problem = inferenceProblem(inference)
    if (problem) throw new Error(problem.reason)
  }
  return {
    kind: 'enhance', engine: inference.definition.id, workflow: planned.workflow, prompt: planned.prompt, seed: job.seed, parameters: planned.parameters, extras: {},
    images: { image: job.image }, cover: { width: Number(planned.parameters.refine_width), height: Number(planned.parameters.refine_height) },
    models: redraw ? modelsOf(inference) : [], stages: [UPSCALER_STAGE], stageLabel: 'Image enhancement', engineFiles: redraw, mask: null,
  }
}

/** Refuses a plan the workflow cannot take: a picture it has no input for, an extra it does not declare. */
export function checkDeclared(prepared: Pick<Prepared, 'workflow' | 'images' | 'extras'>, declared: ReadonlySet<string>): void {
  for (const name of Object.keys(prepared.images)) {
    if (!declared.has(name)) throw new Error(`The ${prepared.workflow} workflow takes no "${name}" picture${name.startsWith('reference') ? ': use fewer reference pictures, or no ControlNet guide' : ''}.`)
  }
  for (const name of Object.keys(prepared.extras)) {
    if (!declared.has(name)) throw new Error(`The ${prepared.workflow} workflow has no parameter "${name}": engine extras are the workflow's own parameters.`)
  }
}

/** The parameters the workflow receives (the pictures are added by the run): the plan's and the extras, without the recorded run notes. */
export function sentParameters(prepared: Pick<Prepared, 'parameters' | 'extras'>): Record<string, WorkflowValue> {
  return withoutControlNotes(withoutRecipeNotes({ ...prepared.parameters, ...prepared.extras })) as Record<string, WorkflowValue>
}

/** The recipe of a finished run: the plan with the parameters the run reports and its notes. */
export function resultOf(prepared: Prepared, recorded: RunParameters): PictureResult {
  return {
    kind: prepared.kind, engine: prepared.engine, workflow: prepared.workflow, prompt: prepared.prompt, seed: prepared.seed,
    params: { ...recorded, ...recipeNotes(prepared.parameters), ...controlNotes(prepared.parameters) },
    models: prepared.models, loras: lorasOf(recorded.loras ?? prepared.parameters.loras),
  }
}
