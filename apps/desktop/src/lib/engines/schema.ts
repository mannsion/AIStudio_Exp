import * as v from 'valibot'
import { H3_CANVAS_ASPECTS } from '../video/h3'
import { REFINE_UPSCALERS } from '../image-inference/refine'
import { FACE_SIZE_STEP } from '../image-inference/face'
import type { H3Preset } from '../h3/types'

/** Shared valibot schema for an engine declaration: used by app/catalog's `engines` AND plugin manifests'
 * `engines`. Declarations never carry `origin` — the registry sets it (`core`, or the declaring plugin id). */
const id = v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-.]*$/))
const text = v.string()
const count = v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(Number.MAX_SAFE_INTEGER))
const roleName = v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/))

const engineFamily = v.union([
  v.strictObject({ is: text, fit: v.picklist(['native', 'compatible']) }),
  v.strictObject({ within: text, fit: v.picklist(['native', 'compatible']) }),
])

export const engineModelRoleSchema = v.strictObject({
  role: roleName,
  label: text,
  kinds: v.array(text),
  families: v.array(engineFamily),
  formats: v.optional(v.array(text)),
  sources: v.optional(v.array(v.picklist(['civitai', 'hf', 'modelscope']))),
  folder: v.optional(text),
  required: v.optional(v.boolean()),
  standardStage: v.optional(id),
  nameHint: v.optional(text),
  offers: v.optional(v.array(v.strictObject({ stage: id, adult: v.optional(v.boolean()) }))),
})

const controlType = v.picklist(['pose', 'depth', 'canny', 'lineart', 'scribble', 'hed', 'mlsd', 'gray'])

/** `label` is the engine's full name ("Qwen-Image 2.1"), `short` its abbreviation ("Qwen 2.1"): the one place either is written. */
const engineBase = {
  id, label: text, short: text, target: text, roles: v.array(engineModelRoleSchema),
  license: v.optional(v.nullable(v.strictObject({ name: text, url: v.pipe(v.string(), v.url()), note: text }))),
}

const comfyImageEngine = v.strictObject({
  ...engineBase,
  runtime: v.literal('comfyui-image'),
  clipSkip: v.optional(v.strictObject({ max: count })),
  preferredFamily: v.nullable(text),
  workflows: v.strictObject({ generate: id, edit: v.optional(id), enhance: v.optional(id), keyframe: v.optional(id) }),
  editing: v.variant('mode', [
    v.strictObject({ mode: v.literal('instruction'), keepFrameWorkflow: v.optional(id), maskWorkflow: v.optional(id), references: v.boolean() }),
    v.strictObject({
      mode: v.literal('img2img'),
      denoise: v.pipe(
        v.strictObject({ min: v.pipe(v.number(), v.finite()), max: v.pipe(v.number(), v.finite()), default: v.pipe(v.number(), v.finite()) }),
        v.check((range) => 0 < range.min && range.min <= range.default && range.default <= range.max && range.max <= 1, 'Denoise must satisfy 0 < minimum ≤ default ≤ maximum ≤ 1.'),
      ),
    }),
    // an engine with no edits (Ideogram 4 is generate-only): it names no edit workflow either
    v.strictObject({ mode: v.literal('none') }),
  ]),
  guidance: v.boolean(),
  promptTokens: v.optional(v.pipe(v.number(), v.integer(), v.minValue(16))),
  defaultAspect: v.optional(v.picklist(H3_CANVAS_ASPECTS)),
  support: v.optional(id),
  refine: v.optional(v.strictObject({
    scale: v.pipe(v.number(), v.finite(), v.minValue(1), v.maxValue(8)),
    strength: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
    upscaler: v.picklist(REFINE_UPSCALERS),
    steps: v.nullable(count),
  })),
  face: v.optional(v.strictObject({
    strength: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
    size: v.pipe(v.number(), v.integer(), v.minValue(64), v.check((size) => size % FACE_SIZE_STEP === 0, `The face pass redraw size is a multiple of ${FACE_SIZE_STEP}.`)),
    padding: v.pipe(v.number(), v.finite(), v.minValue(1)),
    threshold: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
    feather: v.pipe(v.number(), v.integer(), v.minValue(0)),
    steps: v.nullable(count),
  })),
  detail: v.optional(v.strictObject({
    workflow: id,
    strength: v.pipe(v.number(), v.finite(), v.minValue(0.01), v.maxValue(1)),
    referenceStrength: v.pipe(v.number(), v.finite(), v.minValue(0.01), v.maxValue(1)),
    size: v.pipe(v.number(), v.integer(), v.minValue(256), v.check((size) => size % 8 === 0, 'The detail pass redraw size is a multiple of 8.')),
    padding: v.pipe(v.number(), v.finite(), v.minValue(1)),
    feather: v.pipe(v.number(), v.integer(), v.minValue(0)),
    controlStrength: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(2)),
    controlEnd: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
    steps: v.nullable(count),
  })),
  control: v.optional(v.strictObject({
    workflow: id, editWorkflow: v.optional(id), types: v.pipe(v.array(controlType), v.minLength(1)), stage: id, model: v.pipe(v.string(), v.minLength(1)),
    typeParams: v.optional(v.record(controlType, v.record(v.pipe(v.string(), v.regex(/^[a-z][a-z0-9_]*$/)), v.union([v.string(), v.number(), v.boolean()])))),
  })),
  layout: v.optional(v.strictObject({
    format: v.picklist(['flux3', 'moss', 'vgl']),
    edits: v.boolean(),
    maxBoxes: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(64)),
    params: v.optional(v.record(v.pipe(v.string(), v.regex(/^[a-z][a-z0-9_]*$/)), v.union([v.string(), v.number(), v.boolean()]))),
  })),
  performance: v.optional(v.strictObject({
    convert: v.optional(id),
    weightDtype: v.optional(v.picklist(['default', 'fp8_e4m3fn', 'fp8_e4m3fn_fast', 'fp8_e5m2'])),
    attention: v.optional(v.picklist(['pytorch', 'kitchen'])),
    megapixels: v.optional(v.pipe(v.number(), v.finite(), v.minValue(0.25), v.maxValue(16))),
  })),
})

const stepCount = v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(200))
const videoTaskSetup = v.strictObject({
  stage: id,
  model: v.pipe(v.string(), v.minLength(1)),
  lora: v.optional(v.strictObject({ stage: id, name: v.pipe(v.string(), v.minLength(1)), strength: v.pipe(v.number(), v.finite()) })),
  steps: v.strictObject({ draft: stepCount, final: stepCount }),
  sampler: v.pipe(v.string(), v.minLength(1)),
  scheduler: v.pipe(v.string(), v.minLength(1)),
  shift: v.optional(v.strictObject({ video: v.pipe(v.number(), v.minValue(0.01)), audio: v.pipe(v.number(), v.minValue(0.01)) })),
  attention: v.picklist(['pytorch', 'kitchen']),
  sparse: v.optional(v.strictObject({ method: v.picklist(['vsa', 'sol-attn']), value: v.pipe(v.number(), v.finite(), v.minValue(0)), start: v.pipe(v.number(), v.minValue(0), v.maxValue(1)) })),
})

/**
 * The render presets (the video engine's `h3Presets`,): a full sampling setup for each checkpoint
 * family, `H3Preset` of src/lib/h3/types.ts. A sparse attention's `start` and `end` are shares of the steps it acts on, and its
 * `denseBlocks` are block numbers and ranges.
 */
const h3Sparse = v.pipe(v.strictObject({
  method: v.picklist(['sol-attn', 'vsa', 'sla', 'veda']),
  value: v.pipe(v.number(), v.finite(), v.minValue(0)),
  predictor: v.optional(v.nullable(v.pipe(v.string(), v.minLength(1)))),
  referenceSparsity: v.optional(v.nullable(v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(100)))),
  start: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
  end: v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1)),
  sink: v.picklist(['exact_kv_and_rows', 'exact_kv', 'off']),
  denseBlocks: v.pipe(v.string(), v.regex(/^\s*(\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*)?\s*$/, 'Dense blocks are block numbers and ranges, such as "0, 1, 47-49".')),
  extraTokens: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(256)),
  minTokens: v.pipe(v.number(), v.integer(), v.minValue(0)),
  verbose: v.boolean(),
}), v.check((sparse) => sparse.start <= sparse.end, 'Sparse attention must start before it ends.'))
const h3FileName = v.nullable(v.pipe(v.string(), v.minLength(1)))
const h3Sampling = v.strictObject({
  model: v.pipe(v.string(), v.minLength(1)),
  stage: v.nullable(id),
  loras: v.array(v.strictObject({ name: v.pipe(v.string(), v.minLength(1)), strength: v.pipe(v.number(), v.finite()), stage: v.optional(v.nullable(id)) })),
  steps: stepCount,
  sampler: v.pipe(v.string(), v.minLength(1)),
  scheduler: v.pipe(v.string(), v.minLength(1)),
  shift: v.nullable(v.strictObject({ video: v.pipe(v.number(), v.minValue(0.01)), audio: v.pipe(v.number(), v.minValue(0.01)) })),
  attention: v.picklist(['pytorch', 'kitchen']),
  sparse: v.nullable(h3Sparse),
  refDetail: v.picklist(['match', 'max']),
  files: v.strictObject({ textEncoder: h3FileName, vae: h3FileName, audioVae: h3FileName }),
  crf: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(51))),
  stages: v.optional(v.array(id)),
})
const h3Preset: v.GenericSchema<H3Preset> = v.strictObject({ id, label: text, description: text, frames: h3Sampling, references: h3Sampling })

const comfyVideoEngine = v.strictObject({
  ...engineBase,
  runtime: v.literal('comfyui-video'),
  preferredFamily: v.optional(v.nullable(text)),
  workflows: v.strictObject({ generate: id, frames: v.optional(id) }),
  support: id,
  modes: v.optional(v.array(v.strictObject({ id, label: text, description: text, frames: videoTaskSetup, references: videoTaskSetup }))),
  /** The H3 render presets (Video › Scripts reads them; Scratch keeps to `modes`). */
  h3Presets: v.optional(v.array(h3Preset)),
  control: v.optional(v.strictObject({ stage: id, patch: v.pipe(v.string(), v.minLength(1)), types: v.pipe(v.array(text), v.minLength(1)), version: text })),
  embeddings: v.optional(v.strictObject({ stage: id, names: v.array(text) })),
  performance: v.optional(v.strictObject({ convert: v.optional(id) })),
})

const comfyAudioEngine = v.strictObject({
  ...engineBase,
  runtime: v.literal('comfyui-audio'),
  workflows: v.strictObject({ generate: id }),
  support: id,
  sampling: v.strictObject({
    steps: stepCount, cfg: v.pipe(v.number(), v.finite(), v.minValue(0)), sampler: v.pipe(v.string(), v.minLength(1)), scheduler: v.pipe(v.string(), v.minLength(1)),
    encoderCfg: v.pipe(v.number(), v.finite(), v.minValue(0)), topK: count,
  }),
  seconds: v.pipe(
    v.strictObject({ min: v.pipe(v.number(), v.finite()), max: v.pipe(v.number(), v.finite()), default: v.pipe(v.number(), v.finite()) }),
    v.check((range) => 0 < range.min && range.min <= range.default && range.default <= range.max, 'Seconds must satisfy 0 < minimum ≤ default ≤ maximum.'),
  ),
  performance: v.optional(v.strictObject({ convert: v.optional(id) })),
})

// A vision engine: its service, its weights' stage and the pipeline the vision service runs (infrastructure/vision/contracts/api.ts).
const weightsPath = v.pipe(v.string(), v.minLength(1), v.regex(/^[A-Za-z0-9_.-]+(\/[A-Za-z0-9_.-]+)*$/), v.check((path) => !path.split('/').some((part) => part === '..' || part === '.'), 'Weights are a relative path without "." or ".." parts.'))
const imageSize = v.pipe(v.number(), v.integer(), v.minValue(320), v.maxValue(2048), v.check((size) => size % 32 === 0, 'The input size is a multiple of 32.'))
const confidence = v.pipe(v.number(), v.finite(), v.minValue(0), v.maxValue(1))
const visionAnalyzer = v.variant('kind', [
  v.strictObject({ id, kind: v.picklist(['yolo-seg', 'yolo-detect', 'yolo-pose']), weights: weightsPath, imgsz: imageSize, conf: confidence }),
  v.strictObject({ id, kind: v.literal('dwpose'), weights: weightsPath, on: id, conf: confidence }),
])
const visionEngine = v.strictObject({
  id,
  label: text,
  short: text,
  runtime: v.literal('vision'),
  service: id,
  stage: id,
  pipeline: v.strictObject({ id, label: text, analyzers: v.pipe(v.array(visionAnalyzer), v.minLength(1)) }),
})

const soundMode = v.picklist(['custom', 'design', 'clone', 'design-clone'])
const soundCapability = v.picklist(['custom-voice', 'voice-design', 'voice-clone', 'design-clone', 'dialogue', 'instruct', 'x-vector', 'tokenize'])
const soundStageMap = v.strictObject({
  custom: v.optional(id),
  design: v.optional(id),
  clone: v.optional(id),
  tokenizer: v.optional(id),
})
const soundModelPathMap = v.strictObject({
  custom: v.optional(v.pipe(v.string(), v.minLength(1))),
  design: v.optional(v.pipe(v.string(), v.minLength(1))),
  clone: v.optional(v.pipe(v.string(), v.minLength(1))),
  tokenizer: v.optional(v.pipe(v.string(), v.minLength(1))),
})
const soundEngine = v.strictObject({
  ...engineBase,
  runtime: v.literal('engine-sound'),
  engine: id,
  card: v.picklist(['fast', 'other', 'cpu']),
  sampleRate: v.pipe(v.number(), v.integer(), v.minValue(8000), v.maxValue(96000)),
  languages: v.pipe(v.array(v.pipe(v.string(), v.minLength(1))), v.minLength(1)),
  speakers: v.array(v.strictObject({
    id: v.pipe(v.string(), v.minLength(1)),
    label: text,
    gender: v.picklist(['female', 'male']),
    nativeLanguage: text,
    dialect: v.optional(text),
    description: text,
  })),
  variants: v.pipe(v.array(v.strictObject({
    id,
    label: text,
    short: text,
    description: text,
    vramGb: v.pipe(v.number(), v.finite(), v.minValue(1)),
    modes: v.pipe(v.array(soundMode), v.minLength(1)),
    instruct: v.boolean(),
    stages: soundStageMap,
    defaultModels: soundModelPathMap,
  })), v.minLength(1)),
  defaultVariant: id,
  capabilities: v.pipe(v.array(soundCapability), v.minLength(1)),
  defaults: v.strictObject({
    doSample: v.boolean(),
    temperature: v.pipe(v.number(), v.finite(), v.minValue(0.05), v.maxValue(2)),
    topK: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(500)),
    topP: v.pipe(v.number(), v.finite(), v.minValue(0.05), v.maxValue(1)),
    repetitionPenalty: v.pipe(v.number(), v.finite(), v.minValue(0.8), v.maxValue(2)),
    subtalkerDoSample: v.boolean(),
    subtalkerTopK: v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(500)),
    subtalkerTopP: v.pipe(v.number(), v.finite(), v.minValue(0.05), v.maxValue(1)),
    subtalkerTemperature: v.pipe(v.number(), v.finite(), v.minValue(0.05), v.maxValue(2)),
    maxNewTokens: v.pipe(v.number(), v.integer(), v.minValue(64), v.maxValue(8192)),
    nonStreamingMode: v.boolean(),
  }),
})

export const engineDeclarationSchema = v.variant('runtime', [comfyImageEngine, comfyVideoEngine, comfyAudioEngine, soundEngine, visionEngine])

export function checkEngineDeclaration(engine: v.InferOutput<typeof engineDeclarationSchema>): void {
  if (engine.runtime === 'vision') {
    const seen = new Set<string>()
    for (const analyzer of engine.pipeline.analyzers) {
      if (seen.has(analyzer.id)) throw new Error(`Engine ${engine.id}: analyzer ids must be unique.`)
      if (analyzer.kind === 'dwpose' && !engine.pipeline.analyzers.some((earlier) => earlier.id === analyzer.on && earlier.kind === 'yolo-pose' && seen.has(earlier.id))) {
        throw new Error(`Engine ${engine.id}: analyzer "${analyzer.id}" must read an earlier yolo-pose analyzer ("${analyzer.on}").`)
      }
      seen.add(analyzer.id)
    }
    return
  }
  if (new Set(engine.roles.map((role) => role.role)).size !== engine.roles.length) throw new Error(`Engine ${engine.id}: role names must be unique.`)
  if (engine.runtime === 'comfyui-video') {
    if (!engine.roles.some((role) => role.role === 'model')) throw new Error(`Engine ${engine.id}: video engines need a 'model' role.`)
    if (!engine.roles.some((role) => role.role === 'lora')) throw new Error(`Engine ${engine.id}: video engines need a 'lora' role.`)
    if (new Set(engine.modes?.map((mode) => mode.id)).size !== (engine.modes?.length ?? 0)) throw new Error(`Engine ${engine.id}: mode ids must be unique.`)
    if (engine.modes?.length && !engine.workflows.frames) throw new Error(`Engine ${engine.id}: modes need a frames workflow.`)
    if (new Set(engine.h3Presets?.map((preset) => preset.id)).size !== (engine.h3Presets?.length ?? 0)) throw new Error(`Engine ${engine.id}: H3 preset ids must be unique.`)
  }
  if (engine.runtime === 'comfyui-audio') {
    if (!engine.roles.some((role) => role.role === 'model')) throw new Error(`Engine ${engine.id}: audio engines need a 'model' role.`)
  }
  if (engine.runtime === 'engine-sound') {
    if (!engine.roles.some((role) => role.role === 'model')) throw new Error(`Engine ${engine.id}: sound engines need a 'model' role.`)
    if (new Set(engine.variants.map((variant) => variant.id)).size !== engine.variants.length) throw new Error(`Engine ${engine.id}: variant ids must be unique.`)
    if (!engine.variants.some((variant) => variant.id === engine.defaultVariant)) throw new Error(`Engine ${engine.id}: defaultVariant "${engine.defaultVariant}" must be a declared variant.`)
    if (new Set(engine.speakers.map((speaker) => speaker.id.toLowerCase())).size !== engine.speakers.length) throw new Error(`Engine ${engine.id}: speaker ids must be unique.`)
  }
  if (engine.runtime === 'comfyui-image') {
    if (!engine.roles.some((role) => role.role === 'model')) throw new Error(`Engine ${engine.id}: image engines need a 'model' role.`)
    if (!engine.roles.some((role) => role.role === 'lora')) throw new Error(`Engine ${engine.id}: image engines need a 'lora' role.`)
    if (Boolean(engine.workflows.edit) === (engine.editing.mode === 'none')) throw new Error(`Engine ${engine.id}: an edit workflow goes with instruction or img2img editing; an engine with no edits (editing 'none') has none.`)
    if (engine.editing.mode === 'img2img') {
      const { min, max, default: value } = engine.editing.denoise
      if (!(min > 0 && min <= value && value <= max && max <= 1)) throw new Error(`Engine ${engine.id}: denoise bounds are 0 < min ≤ default ≤ max ≤ 1.`)
    }
  }
}
