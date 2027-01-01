import type { VideoEngine } from '~/lib/engines'
import { compileSpec, effectiveSampling } from '~/lib/h3'
import { runLogSegment, sparseVerdict, type SparseVerdict } from '~/lib/h3/readback'
import type { H3Compiled, H3MediaLookup, H3Preset, H3Sampling, H3Spec } from '~/lib/h3/types'
import type { LoraEntry } from '~/lib/image-inference/loras'
import type { StageTimer } from '~/lib/jobs/stage-timer'
import { h3SecondsOf } from '~/lib/video/h3'
import { currentAgentTurn } from '../agents/turn-context'
import { freeComfyMemory, workerLogLines } from '../comfy/client'
import { runWorkflow } from '../comfy/run'
import type { WorkflowValue } from '../comfy/workflows'
import { serviceEndpoint } from '../services/connections'
import { videoEngine } from '../video/engine'
import { H3_ENGINE, levelSound, type H3Media, type H3RunDeps, type H3RunHooks } from '../video/h3'

/**
 * The H3 shot runner: a whole spec of one H3 generation, planned and run. `planShot` turns a spec,
 * a preset and the shot's overrides into the sampling, the spec and its compiled workflow (the shared capability model,
 * `src/lib/h3`); `runH3Spec` runs a compiled spec like `runH3Clip` (`src/server/video/h3.ts`, which this does not touch)
 * runs a clip: the engine's files and the checkpoint's copy first, every file the compile names uploaded, the workflow on
 * the video lane, a run that ran out of GPU memory freed and tried once more, the sound levelled to -16 LUFS. It reports
 * its stages to the caller's stage timer, so a take records where its time went.
 */

/** The presets the catalog declares on the H3 engine (`h3Presets`), none when the catalog declares none. */
export function enginePresets(engine: Pick<VideoEngine, 'h3Presets'>): H3Preset[] {
  return engine.h3Presets ?? []
}

/**
 * Every media key a spec reads, with what it is there: the first and last frames, pinned pictures and clips, audio pins,
 * reference pictures, videos and audio, the clip a continuation opens from, and a control's video, mask or source. A key
 * used twice appears with each use.
 */
export function specInputs(spec: Pick<H3Spec, 'first' | 'last' | 'pins' | 'audioPins' | 'pictures' | 'videos' | 'audios' | 'continueFrom' | 'control'>): { key: string; as: string }[] {
  const inputs: { key: string; as: string }[] = []
  const add = (key: string | null | undefined, as: string) => { if (key) inputs.push({ key, as }) }
  add(spec.first, 'first')
  add(spec.last, 'last')
  for (const pin of spec.pins) add(pin.key, `pin @ ${pin.frame}`)
  for (const pin of spec.audioPins) add(pin.key, `audio @ ${pin.frame}`)
  spec.pictures.forEach((picture, index) => add(picture.key, `reference ${index + 1}`))
  spec.videos.forEach((video, index) => add(video.key, `reference video ${index + 1} (${video.use})`))
  spec.audios.forEach((audio, index) => add(audio.key, `reference audio ${index + 1} (${audio.use})`))
  add(spec.continueFrom?.key, 'continue')
  const control = spec.control
  if (control?.type === 'inpaint') {
    add(control.mask, 'inpaint mask')
    add(control.source.key, 'inpaint source')
  } else if (control?.source.kind === 'video') add(control.source.key, 'control video')
  return inputs
}

/** The distinct media keys a spec reads, in first-use order. */
export const inputKeys = (spec: Parameters<typeof specInputs>[0]): string[] => [...new Set(specInputs(spec).map((input) => input.key))]

export type ShotPlanInput = {
  spec: Omit<H3Spec, 'sampling' | 'seed'>
  engine: VideoEngine
  /** The preset's id (one of the engine's `h3Presets`). */
  preset: string
  /** Sampling fields the shot sets over its preset. */
  overrides?: Partial<H3Sampling>
  /** H3 LoRAs added after the preset's stack and the shot's own (the ones bound to the entities and looks the shot uses). */
  loras?: readonly LoraEntry[]
  seed: number
  /** Replaces the tail of every reference video that has one (a sweep over the tail). */
  tail?: { frames: number; scale: number } | null
  /**
   * The blocking track's layout, made by the caller (`layoutTrack` as JSON, and the set plate's key when the depth control applies):
   * the compile sends it when the spec has a `layout` and a `blocking` track.
   */
  layout?: { track: string; depthPlate?: string | null; depthVideo?: string | null } | null
  /** Save the take's AV latent as the run's second output (`compileSpec`'s `saveLatent`): the ladder's blocking and take passes, and a shot a later shot continues from. */
  saveLatent?: boolean
  media: H3MediaLookup
  /** What a media key is called in the checks' sentences. */
  names?: (key: string) => string | null
}

export type ShotPlan = { preset: H3Preset; sampling: H3Sampling; spec: H3Spec; compiled: H3Compiled }

/**
 * A spec with its sampling worked out and compiled for ComfyUI: the page's prompt pane and checks, the cost line, and the run. A shot
 * with lines runs the lines' sampling (`effectiveSampling`'s lines rule: euler at 12 steps or more).
 */
export function planShot(input: ShotPlanInput): ShotPlan {
  const preset = enginePresets(input.engine).find((item) => item.id === input.preset)
  if (!preset) throw new Error(`There is no preset "${input.preset}": the catalog declares ${enginePresets(input.engine).map((item) => item.id).join(', ') || 'none'}.`)
  const sampling = effectiveSampling(preset, input.spec.task, input.overrides ?? {}, [...input.loras ?? []], { lines: input.spec.words.lines.length > 0 })
  const tail = input.tail
  const videos = tail ? input.spec.videos.map((video) => video.tail ? { ...video, tail: { frames: tail.frames, scale: tail.scale } } : video) : input.spec.videos
  const spec: H3Spec = { ...input.spec, videos, sampling, seed: input.seed }
  const compiled = compileSpec(spec, {
    engine: input.engine, media: input.media, ...input.names ? { names: input.names } : {}, ...input.layout ? { layout: input.layout } : {}, ...input.saveLatent ? { saveLatent: true } : {},
  })
  return { preset, sampling, spec, compiled }
}

/** The `files` value of a blocking track's layout video: the workflow makes it from `control_layout_track`, so nothing is read or sent for it. */
export const BLOCKING_LAYOUT = 'blocking:layout'

/** The media key of a take's saved AV latent (its `latent.safetensors` side file, `ItemSide`): what a continuation's `latent` names. */
export const latentKeyOf = (itemId: string): string => `${itemId}#latent`

/** The files a take was made with, as the record keeps them: the checkpoint, the encoder and VAEs when the shot names them, the control patch. */
export function shotModels(sampling: Pick<H3Sampling, 'model' | 'files'>, params: Record<string, unknown>): { role: string; name: string }[] {
  const models = [{ role: 'model', name: typeof params.model === 'string' && params.model ? params.model : sampling.model }]
  if (sampling.files.textEncoder) models.push({ role: 'text-encoder', name: sampling.files.textEncoder })
  if (sampling.files.vae) models.push({ role: 'vae', name: sampling.files.vae })
  if (sampling.files.audioVae) models.push({ role: 'audio-vae', name: sampling.files.audioVae })
  if (typeof params.control_patch === 'string' && params.control_patch) models.push({ role: 'control', name: params.control_patch })
  return models
}

// ---- running ---------------------------------------------------------------------------------

/** A run that failed for GPU memory (ComfyUI's or PyTorch's words for it). */
const OUT_OF_MEMORY = /out of memory|OutOfMemoryError|CUDA error: out of memory/i
/** How long the worker gets to unload its models after `/free` before the run is tried again. */
const FREE_SETTLE_MS = 3000

/** The compiled file parameters, said the way a person would name the input (for the sentence of a missing file). */
function fileName(parameter: string): string {
  if (parameter === 'first') return 'The first frame'
  if (parameter === 'last') return 'The last frame'
  if (parameter === 'continue_clip') return 'The clip to continue'
  const part = /^(\w+?)_?(\d+)$/.exec(parameter)
  const number = part?.[2] ?? ''
  const base = part?.[1] ?? parameter
  const labels: Record<string, string> = {
    guide: 'Pinned picture', guide_clip: 'Pinned clip', audio_guide: 'Pinned audio', ref: 'Reference picture', ref_video: 'Reference video', ref_audio: 'Reference audio',
    control_video: 'The control video', control_mask: 'The inpaint mask', control_mask_video: 'The inpaint mask video', control_source: 'The inpaint source video', control_depth_video: 'The depth video',
  }
  return `${labels[base] ?? labels[parameter] ?? parameter}${number ? ` ${number}` : ''}`
}

const freeAndSettle = async (service: 'comfyui' | 'comfyui-video') => {
  await freeComfyMemory(service)
  await new Promise((resolve) => setTimeout(resolve, FREE_SETTLE_MS))
}

const defaultSupport: NonNullable<H3RunDeps['support']> = async (stages, signal, report) => {
  const { ensureEngineSupport } = await import('../image-runs/support')
  await ensureEngineSupport(H3_ENGINE, { stages, signal, report })
}

const defaultModelCopy: NonNullable<H3RunDeps['modelCopy']> = async (name, options) => {
  const { ensureModelCopy } = await import('../image-runs/support')
  return await ensureModelCopy(H3_ENGINE, name, options)
}

/** A run reports the engine's waits in plain words. */
const plainStage = (stage: string) => /^(queued|starting the video engine)/i.test(stage) ? 'Waiting for the video engine' : stage

/** A media step's job id: the media service takes letters, digits, "_", "-" and "." only, and a run's own id may hold colons. */
const stepId = (jobId: string, step: string) => `${jobId.replace(/[^A-Za-z0-9_.-]+/g, '-')}-${step}`

export type ShotRunHooks = H3RunHooks & {
  /** Preserve every decoded frame from a workflow output and skip audio processing. */
  decodedFrames?: string
  /** Explicit experiments can forbid automatic retries after GPU memory failure. */
  retryOutOfMemory?: boolean
  /** Told every stage the run enters, so the take records where its time went. */
  timer?: StageTimer
  /** The sound pass (the picture frozen, only the audio re-denoised on the base model without LoRAs): `on` runs it after the render; absent or `off` skips it. The caller resolves `auto`. */
  sound?: { pass: 'on' | 'off'; steps: number; denoise: number }
}

export type ShotRun = {
  /** The levelled clip. */
  bytes: Uint8Array
  seconds: number
  frames: number
  decodedFrames?: Uint8Array[]
  /** The checkpoint ComfyUI loaded: the shot's, or the INT8 ConvRot copy made of it. */
  loader: string
  /** The take's AV latent when the run returned one (`save_latent` asks for it): the side file a continuation carries; null when it did not. */
  latent?: Uint8Array | null
  /** Whether the sparse attention kernel ran, read from the worker's log after the run (`sparseVerdict`); absent when the shot asked for no sparse attention. */
  sparse?: SparseVerdict
  /** The sound pass: whether it ran, or why it did not (the take keeps its rendered sound); absent when it was not asked for. */
  sound?: { ran: boolean; error?: string }
}

/** What one workflow run returns: the video, the worker that made it, and the AV latent as the `latent` extra when the workflow saved one. */
type RunResult = Awaited<ReturnType<typeof runWorkflow>>

/** The workflow parameters of sparse attention, one per method: a run that sent one asked for the sparse kernel, and its log says whether it ran. */
export const SPARSE_PARAMS = ['sparse_tau', 'sparse_vsa', 'sparse_sla', 'sparse_veda'] as const

const defaultWorkerLog: NonNullable<H3RunDeps['workerLog']> = (worker, signal) => workerLogLines(worker, signal)

/** The run's sparse verdict from the worker's log, read now (before another run's lines pile on); `unknown` when the log cannot be read. */
async function sparseReadback(worker: 'comfyui' | 'comfyui-video', signal: AbortSignal, deps: H3RunDeps): Promise<SparseVerdict> {
  try {
    return sparseVerdict(runLogSegment(await (deps.workerLog ?? defaultWorkerLog)(worker, signal)))
  } catch (error) {
    if (signal.aborted) throw error
    console.warn(`[h3] The worker's log could not be read for the take's sparse verdict: ${error instanceof Error ? error.message : error}`)
    return 'unknown'
  }
}

/**
 * Runs one compiled spec to a levelled video. `media` holds the bytes of every key `compiled.files` names (a reference
 * video's tail and a continuation's frames are cut before, `referenceTail`); the engine's support files and the stages the
 * compile asked for are fetched first; the checkpoint runs as its INT8 ConvRot copy when it is another format (made once);
 * a run that ran out of GPU memory frees the worker and goes again once. Progress is in plain stages.
 */
export async function runH3Spec(
  compiled: Omit<Pick<H3Compiled, 'workflow' | 'params' | 'files' | 'stages' | 'prompt'>, 'workflow'> & { workflow: H3Compiled['workflow'] | 'minimax-h3-orbit' | 'minimax-h3-orbit-depth' },
  media: Record<string, H3Media>,
  hooks: ShotRunHooks,
  deps: H3RunDeps = {},
): Promise<ShotRun> {
  const { signal } = hooks
  signal.throwIfAborted()
  const report = (stage: string, value?: { value: number; max: number } | null) => {
    hooks.timer?.stage(stage)
    hooks.progress(stage, value ?? null)
  }
  const counted = (progress: { value: number; max: number } | null | undefined) => progress && progress.max > 0 ? { value: progress.value, max: progress.max } : null

  // every file first: a missing one fails before anything is fetched or uploaded
  const images: Record<string, { bytes: Uint8Array; name: string }> = {}
  for (const [parameter, key] of Object.entries(compiled.files)) {
    if (key === BLOCKING_LAYOUT) continue
    const file = media[key]
    if (!file?.bytes.length) throw new Error(`${fileName(parameter)} has no file to send: it is missing or empty.`)
    images[parameter] = { bytes: file.bytes, name: file.name }
  }
  const frames = Number(compiled.params.length)
  if (!Number.isFinite(frames) || frames < 5) throw new Error('The compiled shot names no length.')

  report('Fetching models')
  await (deps.support ?? defaultSupport)(compiled.stages, signal, (value) => report('Fetching models', counted(value.progress)))
  signal.throwIfAborted()

  // a chosen bf16, fp16 or fp8 checkpoint runs as its INT8 ConvRot copy, made once ("Converting …" with its progress)
  const model = typeof compiled.params.model === 'string' && compiled.params.model ? compiled.params.model : null
  const loader = model
    ? await (deps.modelCopy ?? defaultModelCopy)(model, { signal, report: (value) => report(value.stage, counted(value.progress)) })
    : null
  signal.throwIfAborted()

  const lane = await (deps.engine ?? videoEngine)()
  const params: Record<string, WorkflowValue> = { prompt: compiled.prompt, ...compiled.params as Record<string, WorkflowValue>, ...loader ? { model: loader } : {} }
  // every file goes in `images`: run.ts uploads pictures, videos and audio the same way (each with its own file name); the take's AV
  // latent is the workflow's second output (`latent`) when the compile asked for it
  const render = (jobId: string): Promise<RunResult> => (deps.run ?? runWorkflow)({
    lane: lane.lane, service: lane.service, workspaceId: hooks.workspaceId, jobId, parentId: hooks.parentId ?? currentAgentTurn(), output: 'video' as const, signal,
    workflow: compiled.workflow, params, images, ...params.save_latent === true ? { extras: ['latent'] } : {},
    ...hooks.decodedFrames ? { extraLists: [hooks.decodedFrames] } : {},
    onProgress: (value) => report(plainStage(value.stage), { value: value.value, max: value.max }),
    onPreview: hooks.preview,
  })
  let run: RunResult
  try {
    run = await render(hooks.jobId)
  } catch (error) {
    // the worker still held another model (Ref2VA after FL2VA, the control patch on top): unload everything and try once more
    if (signal.aborted || hooks.retryOutOfMemory === false || !OUT_OF_MEMORY.test(error instanceof Error ? error.message : String(error))) throw error
    report('Out of GPU memory: freeing it and trying again')
    await (deps.free ?? freeAndSettle)(lane.service)
    signal.throwIfAborted()
    run = await render(`${hooks.jobId}:again`)
  }
  signal.throwIfAborted()
  // what the run said in the worker's log, read before another run's lines pile on: whether the sparse kernel ran
  const sparse = SPARSE_PARAMS.some((name) => typeof params[name] === 'number') ? await sparseReadback(run.worker ?? lane.service, signal, deps) : undefined
  let soundResult: ShotRun['sound']
  let clipBytes = run.bytes
  if (hooks.sound?.pass === 'on') {
    report('Cleaning the sound')
    try {
      const cleaned = await (deps.run ?? runWorkflow)({
        lane: lane.lane, service: lane.service, workspaceId: hooks.workspaceId, jobId: `${hooks.jobId}:sound`, parentId: hooks.parentId ?? currentAgentTurn(), output: 'video' as const, signal,
        workflow: 'minimax-h3-audio-refine',
        params: {
          prompt: compiled.prompt, width: params.width!, height: params.height!, length: frames, fps: params.fps ?? 24, seed: params.seed!,
          model: params.model!, loras: [], attention: params.attention ?? 'pytorch attention',
          steps: hooks.sound.steps, sampler: 'euler', scheduler: 'simple', audio_denoise: hooks.sound.denoise, video_denoise: 0,
        },
        images: { clip: { bytes: run.bytes, name: 'take.mp4' } },
        onProgress: (value) => report('Cleaning the sound', { value: value.value, max: value.max }),
      })
      clipBytes = cleaned.bytes
      soundResult = { ran: true }
    } catch (error) {
      if (signal.aborted) throw error
      soundResult = { ran: false, error: error instanceof Error ? error.message : String(error) }
    }
    signal.throwIfAborted()
  }
  if (hooks.decodedFrames) {
    const decodedFrames = run.extraLists?.[hooks.decodedFrames] ?? []
    if (decodedFrames.length !== frames) throw new Error(`Expected ${frames} decoded frames, received ${decodedFrames.length}.`)
    hooks.timer?.end()
    return { bytes: clipBytes, seconds: h3SecondsOf(frames), frames, loader: loader ?? model ?? '', decodedFrames }
  }
  report('Levelling the sound')
  const levelled = await (deps.level ?? levelSound)(clipBytes, { workspaceId: hooks.workspaceId, jobId: stepId(hooks.jobId, 'level'), signal })
  signal.throwIfAborted()
  hooks.timer?.end()
  return { bytes: levelled, seconds: h3SecondsOf(frames), frames, loader: loader ?? model ?? '', latent: run.extras?.latent ?? null, ...sparse ? { sparse } : {}, ...soundResult ? { sound: soundResult } : {} }
}

/** The ComfyUI and Comfy Kitchen versions in a `/system_stats` answer: Kitchen is in `system.comfy_package_versions` (a list of `{ name, installed }`); 'unknown' when it does not say. */
export function comfyVersions(stats: unknown): { comfyui: string; kitchen: string } {
  const system = ((stats as { system?: Record<string, unknown> } | null)?.system ?? {}) as Record<string, unknown>
  const packages = Array.isArray(system.comfy_package_versions) ? system.comfy_package_versions as { name?: unknown; installed?: unknown }[] : []
  const listed = packages.find((entry) => entry && typeof entry.name === 'string' && /kitchen/i.test(entry.name) && typeof entry.installed === 'string')?.installed
  const keyed = Object.entries(system).find(([name, value]) => /kitchen/i.test(name) && typeof value === 'string')?.[1]
  const kitchen = typeof listed === 'string' ? listed : keyed
  return { comfyui: typeof system.comfyui_version === 'string' ? system.comfyui_version : 'unknown', kitchen: typeof kitchen === 'string' ? kitchen : 'unknown' }
}

/** The ComfyUI and Comfy Kitchen versions the video engine runs (its `/system_stats`), for the take's record; 'unknown' when it does not say or cannot be asked in a moment. */
export async function comfySoftware(service: 'comfyui' | 'comfyui-video', ask: typeof fetch = fetch): Promise<{ comfyui: string; kitchen: string }> {
  const unknown = { comfyui: 'unknown', kitchen: 'unknown' }
  try {
    const response = await ask(`${await serviceEndpoint(service)}/system_stats`, { signal: AbortSignal.timeout(3000) })
    if (!response.ok) return unknown
    return comfyVersions(await response.json())
  } catch {
    return unknown
  }
}
