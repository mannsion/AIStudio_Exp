import { engineRegistry, type AudioEngine, type EngineRegistry, type ImageEngine, type VideoEngine } from '../../lib/engines'
import type { GateModel } from '../../lib/models-gate/types'
import { CONTROL_PREPROCESSORS_STAGE } from '../../lib/image-inference/control-plan'
import { refineStages } from '../../lib/image-inference/refine'
import { faceStages } from '../../lib/image-inference/face'
import { detailStages } from '../../lib/image-inference/detail'
import type { AppCatalog } from '../../lib/catalog/schema'
import type { ImageJob } from '../../lib/image-runs/types'
import { readCatalog } from '../catalog/store'
import { readPolicies } from '../policies/store'
import { nextWeightroomChange } from '../events/weightroom'
import { WeightroomUnavailableError } from '../weightroom/client'

/** What a run reports while it waits for its engine's files: downloads and conversions are counted in bytes. */
export type SupportProgress = { stage: string; progress: ImageJob['progress'] }

/** Where a model's converted copy stands (`SupportDeps.variant`): its loader name, its conversion's progress, or why there is none. */
export type ModelVariant =
  | { state: 'present'; name: string }
  | { state: 'converting'; title: string; format: string; progress: { value: number; max: number } | null }
  | { state: 'unsupported'; reason: string }

/** The engines that can run a model's converted copy: image, video and audio engines all declare `performance.convert` the same way. */
export type ModelEngine = ImageEngine | VideoEngine | AudioEngine

/** Where a model's copy stands for the engine (`modelCopyState`): ready to load, being made, left as it is, or no such model. progress is 0-1. */
export type ModelCopyState =
  | { state: 'ready'; runs: string }
  | { state: 'converting'; title: string; progress: number | null }
  | { state: 'as-is'; runs: string; reason: string }
  | { state: 'missing' }

export type SupportDeps = {
  catalog: () => Promise<AppCatalog>
  /** The models gate's state of a support stage; `start` has Weightroom download what is missing. */
  stage: (name: string, start: boolean) => Promise<GateModel[]>
  /**
   * Resolves at the next library change, or when the signal aborts. The default also resolves after
   * `models.supportRecheckMs`, so a change event lost while Weightroom restarted never leaves a run waiting.
   */
  changed: (signal: AbortSignal) => Promise<void>
  /**
   * The converted copy of the installed model this engine loads by `name`, by a Weightroom variant recipe: made (its
   * loader name), being made (started on the first ask), or why not. Null when Weightroom has no such model or the name
   * already is a copy. With `start: false` it only looks: a copy that exists, a conversion that runs, else (nothing started)
   * `converting` with no progress for a model that can be converted, `unsupported` for one that is INT8 already.
   */
  variant?(engine: ModelEngine, name: string, recipe: string, start?: boolean): Promise<ModelVariant | null>
  /** The model a workflow loads by default (its `model` parameter's default), or null: a run naming it fetches its stage like one naming none. */
  workflowDefault?(workflow: string): Promise<string | null>
}

const defaultDeps: SupportDeps = {
  catalog: readCatalog,
  stage: async (name, start) => (await import('../models-gate/gate')).modelsGate().stage(name, start),
  changed: async (signal) => {
    const wait = new AbortController()
    const stop = () => wait.abort()
    signal.addEventListener('abort', stop, { once: true })
    const timer = setTimeout(stop, (await readPolicies()).models.supportRecheckMs)
    try { await nextWeightroomChange(wait.signal) } finally { clearTimeout(timer); signal.removeEventListener('abort', stop) }
  },
  variant: async (engine, name, recipe, start = true) => (await import('../image-inference/catalog')).engineModelVariant(engine, name, recipe, undefined, start),
  workflowDefault: async (workflow) => {
    const value = (await (await import('../comfy/workflows')).loadWorkflow(workflow)).parameters.model?.default
    return typeof value === 'string' && value ? value : null
  },
}

/**
 * The files a run's engine loads are in Weightroom before ComfyUI is asked for them: its support stage (`supportStage`:
 * text encoders, VAE) always, and the workflow's default model when the run names none or names that model (its model role's
 * `standardStage`: a catalog names it while nothing else is installed). Missing ones start downloading and the run waits for them, reporting progress, instead of ComfyUI
 * refusing a loader name it does not have yet (a first run on an engine, or support files that changed).
 *
 * An engine that converts its models (`performance.convert`) then runs the run's model as its converted copy: made once
 * by Weightroom beside the model (the run waits, with progress, the first time) and loaded from then on. A model it
 * cannot convert (already quantized, another layout) runs as it is. Returns the parameters to submit in place of the
 * run's own (the copy's loader name); the run still records the model it asked for, so a replay converts the same way.
 */
export async function ensureEngineSupport(input: { workflow: string; parameters: Record<string, unknown> }, signal: AbortSignal, report: (progress: SupportProgress) => void, deps?: SupportDeps): Promise<Record<string, unknown>>
/**
 * A video or audio run's files, by engine id: the engine's support stage (text encoder, VAEs) and the stages the run names (its
 * mode's model and LoRA, `planH3Run`), else the stage of the engine's standard model. Missing ones start downloading and the
 * run waits, reporting progress.
 */
export async function ensureEngineSupport(engineId: string, options?: { stages?: readonly string[]; signal?: AbortSignal; report?: (progress: SupportProgress) => void }, deps?: SupportDeps): Promise<void>
export async function ensureEngineSupport(first: string | { workflow: string; parameters: Record<string, unknown> }, second?: unknown, third?: unknown, fourth: SupportDeps = defaultDeps): Promise<Record<string, unknown> | void> {
  if (typeof first === 'string') {
    const options = (second ?? {}) as { stages?: readonly string[]; signal?: AbortSignal; report?: (progress: SupportProgress) => void }
    const videoDeps = (third as SupportDeps | undefined) ?? defaultDeps
    const registry = engineRegistry(await videoDeps.catalog())
    const video = registry.get(first)?.runtime === 'comfyui-audio' ? registry.audioDeclaration(first) : registry.videoDeclaration(first)
    const wanted = [...new Set([video.supportStage, ...options.stages ?? [video.modelStage]].filter((stage): stage is string => Boolean(stage)))]
    for (const stage of wanted) await ensureStage(video.label, stage, options.signal ?? new AbortController().signal, options.report ?? (() => {}), videoDeps)
    return
  }
  const input = first
  const signal = second as AbortSignal
  const report = third as (progress: SupportProgress) => void
  const deps = fourth
  const registry = engineRegistry(await deps.catalog())
  const engine = registry.forWorkflow(input.workflow)
  if (!engine) return {}
  // a .gguf model loads through its own loader (`model_gguf`), so the engine's default model is not needed for the run
  const gguf = typeof input.parameters.model_gguf === 'string' && input.parameters.model_gguf.length > 0
  const named = typeof input.parameters.model === 'string' && input.parameters.model ? input.parameters.model : null
  const usesDefaultModel = !gguf && (!named || (deps.workflowDefault ? named === await deps.workflowDefault(input.workflow) : false))
  // a control workflow also needs the engine's control model, and the shared preprocessors when it makes the control picture (a `pre_*` flag)
  const control = registry.isControlWorkflow(input.workflow) && engine.control
  const preprocess = control && Object.entries(input.parameters).some(([name, value]) => name.startsWith('pre_') && value === true)
  // a second pass with an upscale model (`refine_model`) also needs the upscale models (Image Edit's enhance ones), a face pass (`face_model`) its detector,
  // and a detail pass (`detail_region`) the pose and lineart annotators and, held to lines (`detail_control`), the engine's ControlNet
  // a required role beyond the model (Ideogram's unconditional twin) always loads its standard file, so its stage is fetched with the model's
  const required = engine.roles.filter((role) => role.required && role.role !== 'model' && role.standardStage).map((role) => role.standardStage)
  const stages = input.workflow === 'krea2-pose' ? ['krea2-adhit-pose'] : [engine.supportStage, usesDefaultModel ? registry.role(engine.id, 'model')?.standardStage : undefined, ...required, control ? engine.control!.stage : undefined, preprocess ? CONTROL_PREPROCESSORS_STAGE : undefined, ...refineStages(input.parameters), ...faceStages(input.parameters), ...detailStages(input.parameters, engine.control?.stage)]
    .filter((stage): stage is string => Boolean(stage))
  for (const stage of stages) await ensureStage(engine.label, stage, signal, report, deps)
  // the engine's default model is pinned in the format it runs best, so only a model the run names is converted; a merge replaces the model,
  // and a .gguf file runs as it is (its loader takes the file whole)
  if (input.workflow === 'krea2-pose') return {}
  const merged = typeof input.parameters.merge === 'string' && input.parameters.merge.length > 0
  // a run with LoRAs keeps the model as named (full precision): ComfyUI re-rounds a LoRA'd INT8 weight, which adds more noise than the
  // LoRA's own change (measured on Qwen-Image 2.1 and MiniMax H3 Image); without LoRAs the default model runs as its converted copy too
  const loras = Array.isArray(input.parameters.loras) && input.parameters.loras.length > 0
  if (merged || gguf || loras) return {}
  const name = named ?? (deps.workflowDefault ? await deps.workflowDefault(input.workflow) : null)
  return name ? await convertedModel(engine, name, signal, report, deps) : {}
}

/** Shortens manifest model titles for a run's live status card by dropping parenthetical specs and duplicate engine names. */
export function formatDownloadStage(label: string, titles: string[]): string {
  const escapedLabel = label.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const trailingForLabel = new RegExp(`\\s+for\\s+${escapedLabel}$`, 'i')
  const cleaned = titles.map((title) => {
    const trimmed = title.trim()
    const compact = trimmed.replace(/\s*\([^)]*\)\s*$/, '').replace(trailingForLabel, '').trim()
    return compact || trimmed
  })
  return `Downloading ${label}: ${cleaned.join(', ')}`
}

/** Waits for one stage of `models/comfyui.json` to be in Weightroom (downloading what is missing), for files a workflow needs beyond its engine's own (Image Edit's upscaler). */
export function ensureSupportStage(label: string, stage: string, signal: AbortSignal, report: (progress: SupportProgress) => void, deps: SupportDeps = defaultDeps): Promise<void> {
  return ensureStage(label, stage, signal, report, deps)
}

async function ensureStage(label: string, stage: string, signal: AbortSignal, report: (progress: SupportProgress) => void, deps: SupportDeps): Promise<void> {
  let start = true
  for (;;) {
    signal.throwIfAborted()
    let items: GateModel[]
    try { items = await deps.stage(stage, start) } catch (error) {
      // Weightroom down: its files are on disk where ComfyUI reads them, so the run goes on (a file really missing fails in ComfyUI, by name)
      if (!(error instanceof WeightroomUnavailableError || (error as Error)?.name === 'WeightroomUnavailableError')) throw error
      console.warn(`[image-runs] ${label}: Weightroom is not answering; ${stage} is not checked and the run goes on`)
      return
    }
    const failed = items.find((item) => item.state === 'failed')
    if (failed) throw new Error(`${label} needs ${failed.title}, but its download failed: ${failed.error ?? 'no reason given'}`)
    const pending = items.filter((item) => item.state !== 'present')
    if (!pending.length) return
    start = pending.some((item) => item.state === 'missing')
    const done = pending.reduce((sum, item) => sum + (item.progress?.bytesDone ?? 0), 0)
    const total = pending.reduce((sum, item) => sum + (item.progress?.bytesTotal ?? 0), 0)
    report({ stage: formatDownloadStage(label, pending.map((item) => item.title)), progress: total > 0 ? { value: done, max: total, unit: 'bytes' } : null })
    await deps.changed(signal)
  }
}

const warned = new Set<string>()

/** Converted copies seen made this process (engine, model, recipe → loader name): a run uses one while Weightroom is down. */
const madeCopies = new Map<string, string>()

async function convertedModel(engine: ImageEngine, name: string, signal: AbortSignal, report: (progress: SupportProgress) => void, deps: SupportDeps): Promise<Record<string, unknown>> {
  const copy = await copyOf(engine, name, signal, report, deps)
  // the copy is already in the engine's format: nothing is cast again while it loads
  return copy ? { model: copy, weight_dtype: 'default' } : {}
}

/** An official scaled-FP8 file (`*_fp8_scaled`): a mode that names one runs FP8 (ComfyUI's fp8 matrix math), so it is never converted to INT8. */
const FP8_SCALED = /fp8[_-]scaled/i

/**
 * The loader name of the model's converted copy for the engine, made first when it is not there (the caller waits, with
 * progress, the first time): null when the engine converts nothing or the model runs as it is (Weightroom cannot convert
 * it, or has no such model).
 */
async function copyOf(engine: ModelEngine, name: string, signal: AbortSignal, report: (progress: SupportProgress) => void, deps: SupportDeps): Promise<string | null> {
  const recipe = engine.performance?.convert
  if (!recipe || !deps.variant || FP8_SCALED.test(name)) return null
  for (;;) {
    signal.throwIfAborted()
    let variant: ModelVariant | null
    try { variant = await deps.variant(engine, name, recipe) } catch (error) {
      // Weightroom down: the copy made before runs, else the model as it is
      if (!(error instanceof WeightroomUnavailableError || (error as Error)?.name === 'WeightroomUnavailableError')) throw error
      return madeCopies.get(`${engine.id}\n${name}\n${recipe}`) ?? null
    }
    if (variant?.state === 'present') madeCopies.set(`${engine.id}\n${name}\n${recipe}`, variant.name)
    if (!variant) return null
    if (variant.state === 'unsupported') {
      // said once per model and process: every run of an already quantized model asks again
      const key = `${engine.id}\n${name}`
      if (!warned.has(key)) { warned.add(key); console.warn(`[image-runs] ${engine.label} runs ${name} as it is: ${variant.reason}`) }
      return null
    }
    if (variant.state === 'present') return variant.name
    report({ stage: `Converting ${variant.title} to ${variant.format} for ${engine.label}: once, the copy is kept for every later run`, progress: variant.progress && { ...variant.progress, unit: 'bytes' } })
    await deps.changed(signal)
  }
}

function modelEngineOf(registry: EngineRegistry, id: string): ModelEngine {
  const runtime = registry.get(id)?.runtime
  return runtime === 'comfyui-audio' ? registry.audioDeclaration(id) : runtime === 'comfyui-image' ? registry.imageEngine(id) : registry.videoDeclaration(id)
}

/**
 * Where the copy of an installed model stands for an engine that runs checkpoints a run names in place of its own (H3's
 * mode models, Music 3's model): `ready` with the loader name a run submits, `converting` with its progress (0-1), `as-is`
 * when the engine converts nothing or Weightroom cannot convert the model (an INT8 file), `missing` when Weightroom has no
 * such model. With `start: false` it only looks: Weightroom's variant call starts a conversion, so an unmade copy with no
 * conversion running answers `converting` with no progress (the first run makes it), and nothing is ever started.
 */
export async function modelCopyState(engineId: string, name: string, start: boolean, deps: SupportDeps = defaultDeps): Promise<ModelCopyState> {
  const engine = modelEngineOf(engineRegistry(await deps.catalog()), engineId)
  const recipe = engine.performance?.convert
  if (!recipe || !deps.variant) return { state: 'as-is', runs: name, reason: `${engine.label} runs its checkpoints as they are.` }
  if (FP8_SCALED.test(name)) return { state: 'as-is', runs: name, reason: 'it is scaled FP8 already' }
  const variant = await deps.variant(engine, name, recipe, start)
  if (!variant) return { state: 'missing' }
  if (variant.state === 'unsupported') return { state: 'as-is', runs: name, reason: variant.reason }
  if (variant.state === 'present') return { state: 'ready', runs: variant.name }
  return { state: 'converting', title: variant.title, progress: variant.progress && variant.progress.max > 0 ? variant.progress.value / variant.progress.max : null }
}

/**
 * The loader name a run of the engine submits for a model it was told to use: the model's converted copy, made first when
 * it is not there (starts the conversion and waits for it, reporting its byte progress), or the name itself when the engine
 * converts nothing or the model runs as it is.
 */
export async function ensureModelCopy(engineId: string, name: string, options: { signal: AbortSignal; report: (progress: SupportProgress) => void }, deps: SupportDeps = defaultDeps): Promise<string> {
  const engine = modelEngineOf(engineRegistry(await deps.catalog()), engineId)
  return await copyOf(engine, name, options.signal, options.report, deps) ?? name
}
