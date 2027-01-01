import type { VideoEngine, VideoMode, VideoTaskSetup } from '~/lib/engines/types'
import { H3_CONTINUE_FRAMES, H3_FPS, H3_LIMITS, h3Frames, h3GuideFrame, h3SecondsOf, h3TailFrames } from '~/lib/video/h3'
import { type H3LoraRecipe, h3SplitTurbo, h3Tuned } from '~/lib/video/h3-sampling'
import type { H3Clip, H3Recipe, H3Tuning, H3Words } from '~/lib/video/types'
import { currentAgentTurn } from '../agents/turn-context'
import { freeComfyMemory, type PreviewFrame } from '../comfy/client'
import { runWorkflow } from '../comfy/run'
import type { WorkflowValue } from '../comfy/workflows'
import type { SupportProgress } from '../image-runs/support'
import { media } from '../media/client'
import { videoEngine } from './engine'

/**
 * The MiniMax H3 runner every H3 feature shares (Scratch's and Scripts' takes): how a clip runs in an engine
 * mode (`planH3Run`), and one run from the files to a levelled clip (`runH3Clip`). The prompt is written elsewhere
 * (`src/lib/video/h3-prompt.ts`); the workflows and their parameter names are `minimax-h3-fl2va` and `minimax-h3-ref2va`.
 */

/** The catalog id of the one video engine. */
export const H3_ENGINE = 'minimax-h3'
/** EBU R128 loudness every take and render plays at: the streaming level (-16 LUFS integrated, -1.5 dBTP true peak), so a quiet take is heard and the clips match. */
export const H3_LOUDNESS = { integrated: -16, truePeak: -1.5 }

/** A run that failed for GPU memory (ComfyUI's or PyTorch's words for it). */
const OUT_OF_MEMORY = /out of memory|OutOfMemoryError|CUDA error: out of memory/i
/** How long the worker gets to unload its models after `/free` before the run is tried again (it frees between runs). */
const H3_FREE_SETTLE_MS = 3000

/** The video mode on the engine: the one named, else the engine's first (its default). */
export function videoModeOf(engine: Pick<VideoEngine, 'id' | 'modes'>, id: string): VideoMode {
  const modes = engine.modes ?? []
  const mode = modes.find((item) => item.id === id) ?? modes[0]
  if (!mode) throw new Error(`The video engine ${engine.id} declares no modes.`)
  return mode
}

export type H3Plan = {
  workflow: string
  steps: number
  /** The workflow parameters that come from how the clip runs; the prompt, size, length, fps, seed and the clip's files are added by the caller. */
  params: Record<string, WorkflowValue>
  /** The stages of `models/comfyui.json` the run needs, support files first. */
  stages: string[]
  recipe: H3Recipe
  /** What the sampling rules changed for the weights in use (`h3Tuned`), in plain words. */
  notes: string[]
}

/** The parameter each sparse attention method sets. */
const SPARSE_PARAM = { vsa: 'sparse_vsa', 'sol-attn': 'sparse_tau', sla: 'sparse_sla' } as const

/**
 * How one clip runs: the workflow of its task, the mode's setup for that task with the tuning's overrides over the mode's
 * (steps, sampler, scheduler, flow shifts, attention, sparse attention), the LoRAs (the mode's, then the tuning's), the Fun
 * ControlNet's patch when the clip has a control, and the stages it needs (the engine's support files, the mode's model and
 * LoRA, the control patch, the style embeddings when `words` use any). A `checkpoint` of the tuning loads in place of the mode's
 * model: its file is installed already, so the mode's model stage is not fetched (the support files and the mode's LoRA are),
 * and VSA sparse attention is left off, since it works only with the weights trained with it (FastH3's own). The recipe's
 * `model` is the checkpoint as chosen, else the mode's model.
 */
export function planH3Run(engine: Pick<VideoEngine, 'id' | 'modes' | 'workflows' | 'supportStage' | 'control' | 'embeddings'>, clip: H3Clip, tuning: H3Tuning, words?: Pick<H3Words, 'embeddings'>, recipes: readonly H3LoraRecipe[] = []): H3Plan {
  const mode = videoModeOf(engine, tuning.mode)
  const setup: VideoTaskSetup = clip.task === 'frames' ? mode.frames : mode.references
  const workflow = clip.task === 'frames' ? engine.workflows.frames : engine.workflows.generate
  if (!workflow) throw new Error(`The video engine ${engine.id} has no workflow for shots with pictures.`)
  const chosenSteps = tuning.steps ?? setup.steps[tuning.quality]
  const chosenSampler = tuning.sampler ?? setup.sampler
  const chosenScheduler = tuning.scheduler ?? setup.scheduler
  const chosenShift = tuning.shift ?? setup.shift ?? null
  const attention = tuning.attention ?? setup.attention
  // false: dense even when the mode is sparse; null: the mode's own
  const chosen = tuning.sparse === false ? null : tuning.sparse ?? setup.sparse ?? null
  const checkpoint = tuning.checkpoint || null
  // VSA has no input on the reference workflow: there it runs dense (a note says so), never a refusal
  const sparse = chosen?.method === 'vsa' && clip.task !== 'frames' ? null : chosen
  const chosenLoras = [...setup.lora ? [{ name: setup.lora.name, strength: setup.lora.strength }] : [], ...tuning.loras.map((lora) => ({ name: lora.name, strength: lora.strength ?? 1 }))]
  // the weights in use set their own sampling (src/lib/video/h3-sampling.ts); what the user set themselves stays
  const tuned = h3Tuned(checkpoint ?? setup.model, { steps: chosenSteps, sampler: chosenSampler, scheduler: chosenScheduler, shift: chosenShift, loras: chosenLoras },
    { steps: tuning.steps != null, sampler: tuning.sampler != null, scheduler: tuning.scheduler != null, shift: tuning.shift != null }, recipes)
  const { steps, sampler, scheduler, shift, loras } = tuned.run
  // a speed LoRA goes through the dedicated turbo nodes (bypass adapter and turbo sampler), the rest through the LoRA chain
  const split = h3SplitTurbo(loras)
  const params: Record<string, WorkflowValue> = {
    model: checkpoint ?? setup.model, steps, sampler, scheduler, loras: split.rest,
    ...split.turbo ? { turbo_lora: split.turbo.name, turbo_lora_strength: split.turbo.strength } : {},
    attention: attention === 'kitchen' ? 'comfy kitchen attention' : 'pytorch attention',
    ...shift ? { shift_video: shift.video, shift_audio: shift.audio } : {},
    ...sparse ? { [SPARSE_PARAM[sparse.method]]: sparse.value, sparse_start: sparse.start, ...'end' in sparse && sparse.end < 1 ? { sparse_end: sparse.end } : {} } : {},
    ...clip.task === 'references' ? { ref_detail: tuning.refDetail } : {},
  }
  const stages = [engine.supportStage, ...checkpoint ? [] : [setup.stage], ...setup.lora ? [setup.lora.stage] : []]
  if (clip.control) {
    if (!engine.control) throw new Error(`The video engine ${engine.id} has no Fun ControlNet declared, so a clip cannot follow a control.`)
    stages.push(engine.control.stage)
    Object.assign(params, { control_patch: engine.control.patch, control_strength: clip.control.strength, control_start: clip.control.start, control_end: clip.control.end })
  }
  if (words?.embeddings.length) {
    if (!engine.embeddings) throw new Error(`The video engine ${engine.id} has no style embeddings declared.`)
    stages.push(engine.embeddings.stage)
  }
  const recipe: H3Recipe = { mode: mode.id, task: clip.task, workflow, model: checkpoint ?? setup.model, steps, sampler, scheduler, shift, loras }
  return { workflow, steps, params, stages, recipe, notes: tuned.notes }
}

/** A take's sound at H3_LOUDNESS through the media service (EBU R128 loudnorm; the picture is copied untouched). */
export async function levelSound(clip: Uint8Array, options: { workspaceId: string; jobId: string; signal: AbortSignal }): Promise<Uint8Array> {
  try {
    await media.run({ op: 'normalize', input: 'take.mp4', loudness: H3_LOUDNESS, output: 'levelled.mp4' }, [{ name: 'take.mp4', bytes: clip }], { ...options, parentId: currentAgentTurn() })
    return new Uint8Array(await new Response(await media.download(options.jobId, 'levelled.mp4')).arrayBuffer())
  } finally {
    await media.cleanup(options.jobId)
  }
}

// ---- one run ------------------------------------------------------------------------------

/** A file the clip names by key: its bytes, its own file name (the extension tells the kind) and its media type. */
export type H3Media = { bytes: Uint8Array; name: string; type: string }

export type H3RunInput = {
  clip: H3Clip
  /** The prompt as `renderH3Prompt` wrote it (or the raw override). */
  prompt: string
  tuning: H3Tuning
  /** Every file the clip names, by the clip's keys. */
  media: Record<string, H3Media>
  /**
   * An exact frame count on H3's 17k+5 grid in place of the clip's seconds: for a LoRA trained at its own length (73 frames, say,
   * shorter than the 4 s a clip may otherwise run).
   */
  frames?: number
}

export type H3RunHooks = {
  workspaceId: string
  jobId: string
  parentId?: string | null
  signal: AbortSignal
  progress: (stage: string, progress?: { value: number; max: number } | null) => void
  /** Each live preview frame of the run as it is sampled: `runH3Spec` passes them on, `runH3Clip` does not. */
  preview?: (frame: PreviewFrame) => void
}

export type H3RunDeps = {
  /** What the model library knows of the H3 LoRAs (default: the H3 catalog from Weightroom); tests pass their own, so they never call it. */
  pages?: () => Promise<{ name: string; recipeSteps?: number | null; recommended: number | null }[]>
  /** The video lane (default: `videoEngine()`). */
  engine?: typeof videoEngine
  /** The video engine's declaration: its workflows, modes, control and embeddings. */
  declaration?: () => Promise<VideoEngine>
  /** Waits for the engine's files: its support stage and the given stages of `models/comfyui.json`, downloading what is missing. */
  support?: (stages: readonly string[], signal: AbortSignal, report: (progress: SupportProgress) => void) => Promise<void>
  run?: typeof runWorkflow
  /** Frees the service's GPU memory before a run that ran out of it is tried again (default: ComfyUI's `/free`, then a short wait). */
  free?: (service: 'comfyui' | 'comfyui-video') => Promise<void>
  /** Brings the clip's sound to H3_LOUDNESS (default: `levelSound`). */
  level?: (clip: Uint8Array, options: { workspaceId: string; jobId: string; signal: AbortSignal }) => Promise<Uint8Array>
  media?: Pick<typeof media, 'run' | 'download' | 'cleanup'>
  /** Readies a chosen checkpoint (default: `ensureModelCopy` of the image-run support): waits for its INT8 ConvRot copy when it needs one and answers the loader name to submit. */
  modelCopy?: (name: string, options: { signal: AbortSignal; report: (progress: { stage: string; progress: { value: number; max: number; unit?: string } | null }) => void }) => Promise<string>
  /** The worker's recent log lines (default: ComfyUI's `/internal/logs/raw` through the gateway): what a run said that its job record does not carry, read right after it ends. */
  workerLog?: (worker: 'comfyui' | 'comfyui-video', signal: AbortSignal) => Promise<string[]>
}

const freeAndSettle = async (service: 'comfyui' | 'comfyui-video') => {
  await freeComfyMemory(service)
  await new Promise((resolve) => setTimeout(resolve, H3_FREE_SETTLE_MS))
}

/** What the model library knows of an H3 LoRA: the steps its recipe asks for and the strength its page recommends (Weightroom's list). */
type H3LoraPage = H3LoraRecipe & { recommended: number | null }
const loraPages = async (): Promise<H3LoraPage[]> => {
  const { engineModelCatalog } = await import('~/server/image-inference/catalog')
  return (await engineModelCatalog(H3_ENGINE)).loras.map((lora) => ({ name: lora.name, recipeSteps: lora.recipeSteps ?? null, recommended: lora.strength?.recommended ?? null }))
}

/** A LoRA's strength with null (follow the page) replaced by its page's recommendation within -2..2, else 1. */
const followPage = (strength: number | null, page: H3LoraPage | undefined): number =>
  strength ?? (typeof page?.recommended === 'number' && Number.isFinite(page.recommended) ? Math.min(2, Math.max(-2, page.recommended)) : 1)

/** LoRAs with every null strength resolved from the H3 model catalog (a catalog that cannot be read leaves 1). */
export async function resolveH3Loras<T extends { name: string; strength: number | null }>(loras: readonly T[]): Promise<(T & { strength: number })[]> {
  const pages = loras.some((lora) => lora.strength === null) ? await loraPages().catch(() => []) : []
  return loras.map((lora) => ({ ...lora, strength: followPage(lora.strength, pages.find((page) => page.name === lora.name)) }))
}

const defaultDeclaration = async () => {
  const [{ engineRegistry }, { readCatalog }] = await Promise.all([import('~/lib/engines'), import('~/server/catalog/store')])
  return engineRegistry(await readCatalog()).videoDeclaration(H3_ENGINE)
}
const defaultSupport: NonNullable<H3RunDeps['support']> = async (stages, signal, report) => {
  const { ensureEngineSupport } = await import('~/server/image-runs/support')
  await ensureEngineSupport(H3_ENGINE, { stages, signal, report })
}

const defaultModelCopy: NonNullable<H3RunDeps['modelCopy']> = async (name, options) => {
  const { ensureModelCopy } = await import('~/server/image-runs/support')
  return await ensureModelCopy(H3_ENGINE, name, options)
}

/** A run reports the engine's waits in plain words. */
const plainStage = (stage: string) => /^(queued|starting the video engine)/i.test(stage) ? 'Waiting for the video engine' : stage

/** A media step's job id: the media service takes letters, digits, "_", "-" and "." only, and a run's own id may hold colons (`video:take:<id>`). */
const mediaStepId = (jobId: string, step: string) => `${jobId.replace(/[^A-Za-z0-9_.-]+/g, '-')}-${step}`

const fileOf = (files: Record<string, H3Media>, key: string, what: string): H3Media => {
  const file = files[key]
  if (!file?.bytes.length) throw new Error(`${what} has no file to send: it is missing or empty.`)
  return file
}

/** What a clip's parts become in the workflow: the uploaded files by parameter and the values beside them. */
export function h3WorkflowInputs(clip: H3Clip, files: Record<string, H3Media>): { images: Record<string, { bytes: Uint8Array; name: string }>; values: Record<string, WorkflowValue> } {
  const images: Record<string, { bytes: Uint8Array; name: string }> = {}
  const values: Record<string, WorkflowValue> = {}
  const put = (parameter: string, key: string, what: string) => {
    const file = fileOf(files, key, what)
    images[parameter] = { bytes: file.bytes, name: file.name }
  }
  const references = clip.task === 'references'
  // the reference model continues a clip (its last frames pinned at 0, beside it as a reference video), never a single picture
  if (references && (clip.first || clip.last)) throw new Error('The reference model cannot hold an exact first or last frame: move the picture into the cast or the guides, or take the references out.')
  if (!references && (clip.pictures.length || clip.videos.length || clip.audios.length)) throw new Error('A clip with reference pictures, videos or audio runs on the reference model.')
  if (clip.guides.length > H3_LIMITS.guides) throw new Error(`A clip takes at most ${H3_LIMITS.guides} guide pictures.`)

  if (clip.first) put('first', clip.first, 'The first frame')
  if (clip.last) put('last', clip.last, 'The last frame')
  for (const [index, guide] of clip.guides.entries()) {
    put(`guide_${index + 1}`, guide.key, `Guide ${index + 1}`)
    values[`guide_${index + 1}_frame`] = h3GuideFrame(guide.at, clip.seconds)
  }
  if (clip.audioAt) {
    put('audio_guide', clip.audioAt.key, 'The audio clip')
    values.audio_guide_frame = h3GuideFrame(clip.audioAt.at, clip.seconds)
  }
  for (const [index, picture] of clip.pictures.entries()) put(`ref_${index + 1}`, picture.key, `Reference picture "${picture.name}"`)
  for (const [index, video] of clip.videos.entries()) {
    put(`ref_video_${index + 1}`, video.key, `Reference video ${index + 1}`)
    values[`ref_video_audio_${index + 1}`] = video.audio
  }
  for (const [index, audio] of clip.audios.entries()) put(`ref_audio_${index + 1}`, audio.key, `Reference audio ${index + 1}`)

  const control = clip.control
  if (control) {
    if (control.type === 'inpaint') {
      // the workflow loads a picture mask with LoadImage and a video mask with LoadVideo: one parameter each
      const mask = fileOf(files, control.mask, 'The inpaint mask')
      put(mask.type.startsWith('video/') ? 'control_mask_video' : 'control_mask', control.mask, 'The inpaint mask')
      put('control_source', control.source.key, 'The inpaint source video')
    } else if (control.source.kind === 'video') {
      put('control_video', control.source.key, 'The control video')
      // the video's own pose, depth or edges are read per frame when it is not already the control map
      if (control.source.preprocess && !['pose', 'depth', 'canny'].includes(control.type)) throw new Error(`Only pose, depth and canny controls can be read from a video: a ${control.type} control video must already be the map.`)
      values.control_pre = control.source.preprocess ? control.type : ''
    } else {
      // a pose rig: its poses keyed at their frames, interpolated per frame by the workflow
      const keys = control.source.rig.keys.map((key) => ({ frame: h3GuideFrame(key.at, clip.seconds), pose: key.pose })).sort((a, b) => a.frame - b.frame)
      values.control_pose_track = JSON.stringify({ width: control.source.rig.width, height: control.source.rig.height, frames: h3Frames(clip.seconds), keys })
    }
  }
  return { images, values }
}

/**
 * The last `count` frames of a clip: the media service probes it, then cuts them (an assemble of one clip with its start
 * trimmed, frame-exact at the clip's own rate), with its sound when `audio`. A clip shorter than `count` is sent whole. `step`
 * names the media jobs (one per cut of a run). Opens a continued clip (`H3_CONTINUE_FRAMES`) and sends a reference video's end.
 */
async function videoTail(source: H3Media, count: number, audio: boolean, step: string, hooks: Pick<H3RunHooks, 'workspaceId' | 'jobId' | 'parentId' | 'signal'>, service: NonNullable<H3RunDeps['media']>): Promise<Uint8Array> {
  const input = `source${/\.[a-z0-9]{2,4}$/i.exec(source.name)?.[0] ?? '.mp4'}`
  const probeId = mediaStepId(hooks.jobId, `${step}-probe`)
  const cutId = mediaStepId(hooks.jobId, step)
  const options = (jobId: string) => ({ workspaceId: hooks.workspaceId, jobId, parentId: hooks.parentId ?? currentAgentTurn(), signal: hooks.signal })
  try {
    const { probe } = await service.run({ op: 'probe', input }, [{ name: input, bytes: source.bytes }], options(probeId))
    const video = probe?.video
    if (!video) throw new Error('The clip to cut has no picture.')
    const frames = video.frames ?? Math.round((probe.durationMs / 1000) * video.fps)
    await service.run({
      op: 'assemble', clips: [{ input, trimStartFrames: Math.max(0, frames - count) }], fps: H3_FPS, size: { width: video.width, height: video.height },
      codec: 'h264', quality: 'intermediate', clipAudio: audio ? 'keep' : 'none', output: 'tail.mp4',
    }, [{ name: input, bytes: source.bytes }], options(cutId))
    return new Uint8Array(await new Response(await service.download(cutId, 'tail.mp4')).arrayBuffer())
  } finally {
    await Promise.all([service.cleanup(probeId), service.cleanup(cutId)])
  }
}

/** The sound pass a tuning without its own runs: when a LoRA is on, 8 steps at 0.7. */
const DEFAULT_SOUND = { pass: 'auto' as const, steps: 8, denoise: 0.7 }

/**
 * The sound pass on a finished clip (`minimax-h3-audio-refine`): its picture frozen, its audio re-denoised for `sound.steps` at
 * `sound.denoise` on `model` without any LoRA, with the clip's own prompt and seed. Shared by a take's pass and H3Test's Clean sound.
 */
async function soundPass(bytes: Uint8Array, run: { prompt: string; clip: Pick<H3Clip, 'width' | 'height'>; frames: number; seed: number; model: string; attention: WorkflowValue; sound: { steps: number; denoise: number } },
  lane: Awaited<ReturnType<typeof videoEngine>>, hooks: H3RunHooks, deps: H3RunDeps): Promise<Uint8Array> {
  hooks.progress('Cleaning the sound')
  const cleaned = await (deps.run ?? runWorkflow)({
    lane: lane.lane, service: lane.service, workspaceId: hooks.workspaceId, jobId: `${hooks.jobId}:sound`, parentId: hooks.parentId ?? currentAgentTurn(), output: 'video' as const, signal: hooks.signal,
    workflow: 'minimax-h3-audio-refine',
    params: {
      prompt: run.prompt, width: run.clip.width, height: run.clip.height, length: run.frames, fps: H3_FPS, seed: run.seed,
      model: run.model, loras: [], attention: run.attention,
      steps: run.sound.steps, sampler: 'euler', scheduler: 'simple', audio_denoise: run.sound.denoise, video_denoise: 0,
    },
    images: { clip: { bytes, name: 'take.mp4' } },
    onProgress: (value) => hooks.progress('Cleaning the sound', { value: value.value, max: value.max }),
  })
  return cleaned.bytes
}

/**
 * The sound pass alone on a finished take (H3Test's Clean sound): the model its take ran on (the mode's, or its chosen checkpoint's
 * INT8 copy), the take's prompt, seed and sound settings, then the sound levelled again. The picture is kept; the caller saves the bytes.
 */
export async function runH3SoundPass(input: { bytes: Uint8Array; clip: H3Clip; prompt: string; tuning: H3Tuning; frames: number }, hooks: H3RunHooks, deps: H3RunDeps = {}): Promise<Uint8Array> {
  const { signal, progress } = hooks
  signal.throwIfAborted()
  const declaration = await (deps.declaration ?? defaultDeclaration)()
  const plan = planH3Run(declaration, input.clip, { ...input.tuning, loras: [] })
  progress('Fetching models', null)
  await (deps.support ?? defaultSupport)(plan.stages, signal, (value) => progress('Fetching models', value.progress && value.progress.max > 0 ? { value: value.progress.value, max: value.progress.max } : null))
  const loader = input.tuning.checkpoint
    ? await (deps.modelCopy ?? defaultModelCopy)(input.tuning.checkpoint, {
      signal, report: (value) => progress(value.stage, value.progress && value.progress.max > 0 ? { value: value.progress.value, max: value.progress.max } : null),
    })
    : null
  signal.throwIfAborted()
  const lane = await (deps.engine ?? videoEngine)()
  const sound = input.tuning.sound ?? DEFAULT_SOUND
  const cleaned = await soundPass(input.bytes, { prompt: input.prompt, clip: input.clip, frames: input.frames, seed: input.tuning.seed, model: loader ?? String(plan.params.model), attention: plan.params.attention!, sound }, lane, hooks, deps)
  signal.throwIfAborted()
  progress('Levelling the sound')
  return await (deps.level ?? levelSound)(cleaned, { workspaceId: hooks.workspaceId, jobId: mediaStepId(hooks.jobId, 'level'), signal })
}

/**
 * Runs one clip to a levelled video: the engine's files are fetched first, the clip's parts become workflow inputs
 * (`h3WorkflowInputs`; a continued clip is cut to its last frames by the media service), `runWorkflow` renders on the video
 * lane, and the sound is brought to H3_LOUDNESS. Progress is reported in plain stages ("Fetching models", "Waiting for the
 * video engine", then the workflow's own: "Loading", "Sampling", "Decoding"; "Levelling the sound"). The caller saves the bytes.
 */
export async function runH3Clip(input: H3RunInput, hooks: H3RunHooks, deps: H3RunDeps = {}): Promise<{ bytes: Uint8Array; seconds: number; recipe: H3Recipe; notes?: string[] }> {
  const { clip, tuning } = input
  const { signal, progress } = hooks
  signal.throwIfAborted()
  const declaration = await (deps.declaration ?? defaultDeclaration)()
  // style embeddings are written into the prompt; their files are fetched when it uses any
  const embeddings = [...input.prompt.matchAll(/(?:^|\s)embedding:([^\s,]+)/g)].map((match) => match[1]!)
  // what the library knows of the LoRAs in use (the steps their own recipes ask for); a run goes on without it
  const pages = tuning.loras.length ? await (deps.pages ?? loraPages)().catch(() => []) : []
  // a strength of null follows its LoRA's page
  const resolved: H3Tuning = { ...tuning, loras: tuning.loras.map((lora) => ({ name: lora.name, strength: followPage(lora.strength, pages.find((page) => page.name === lora.name)) })) }
  const plan = planH3Run(declaration, clip, resolved, { embeddings }, pages)
  const inputs = h3WorkflowInputs(clip, input.media)

  progress('Fetching models', null)
  await (deps.support ?? defaultSupport)(plan.stages, signal, (value) => progress('Fetching models', value.progress && value.progress.max > 0 ? { value: value.progress.value, max: value.progress.max } : null))
  signal.throwIfAborted()

  // a chosen bf16, fp16 or fp8 checkpoint runs as its INT8 ConvRot copy, made once ("Converting …" with its progress)
  const loader = tuning.checkpoint
    ? await (deps.modelCopy ?? defaultModelCopy)(tuning.checkpoint, {
      signal, report: (value) => progress(value.stage, value.progress && value.progress.max > 0 ? { value: value.progress.value, max: value.progress.max } : null),
    })
    : null
  signal.throwIfAborted()

  const service = deps.media ?? media
  if (clip.continueFrom) {
    progress('Cutting the clip to continue')
    const tail = await videoTail(fileOf(input.media, clip.continueFrom.key, 'The clip to continue'), H3_CONTINUE_FRAMES, clip.continueFrom.audio, 'tail', hooks, service)
    inputs.images.continue_clip = { bytes: tail, name: 'continue.mp4' }
    inputs.values.continue_audio = clip.continueFrom.audio
  }
  // a reference video sent by its end: its last frames (on H3's grid) with their sound
  for (const [index, video] of clip.videos.entries()) {
    if (!video.last) continue
    progress('Cutting the reference video')
    const tail = await videoTail(fileOf(input.media, video.key, `Reference video ${index + 1}`), h3TailFrames(video.last), video.audio, `ref-${index + 1}`, hooks, service)
    inputs.images[`ref_video_${index + 1}`] = { bytes: tail, name: `ref-${index + 1}.mp4` }
  }

  const lane = await (deps.engine ?? videoEngine)()
  if (input.frames !== undefined && !(Number.isInteger(input.frames) && input.frames >= 5 && (input.frames - 5) % 17 === 0)) {
    throw new Error(`H3 renders 17k+5 frames: ${input.frames} is not on that grid.`)
  }
  const frames = input.frames ?? h3Frames(clip.seconds)
  const params: Record<string, WorkflowValue> = { prompt: input.prompt, width: clip.width, height: clip.height, length: frames, fps: H3_FPS, seed: tuning.seed, ...plan.params, ...loader ? { model: loader } : {}, ...inputs.values }
  // every file goes in `images`: run.ts uploads pictures, videos and audio the same way (each with its own file name)
  const render = (jobId: string) => (deps.run ?? runWorkflow)({
    lane: lane.lane, service: lane.service, workspaceId: hooks.workspaceId, jobId, parentId: hooks.parentId ?? currentAgentTurn(), output: 'video' as const, signal,
    workflow: plan.workflow, params, images: inputs.images,
    onProgress: (value) => progress(plainStage(value.stage), { value: value.value, max: value.max }),
  })
  let bytes: Uint8Array
  try {
    ({ bytes } = await render(hooks.jobId))
  } catch (error) {
    // the worker still held another model (Ref2VA after FL2VA, the control patch on top): unload everything and try once more
    if (signal.aborted || !OUT_OF_MEMORY.test(error instanceof Error ? error.message : String(error))) throw error
    progress('Out of GPU memory: freeing it and trying again')
    await (deps.free ?? freeAndSettle)(lane.service)
    signal.throwIfAborted()
    ;({ bytes } = await render(`${hooks.jobId}:again`))
  }
  signal.throwIfAborted()
  // the sound pass: the picture frozen, the audio re-denoised on the base model without any LoRA; a failure keeps the take as rendered
  const sound = tuning.sound ?? DEFAULT_SOUND
  const soundOn = sound.pass === 'on' || (sound.pass === 'auto' && (tuning.loras.length > 0))
  const notes = [...plan.notes]
  let recipe = plan.recipe
  if (soundOn) {
    try {
      bytes = await soundPass(bytes, { prompt: input.prompt, clip, frames, seed: tuning.seed, model: loader ?? String(plan.params.model), attention: plan.params.attention!, sound }, lane, hooks, deps)
      recipe = { ...recipe, sound: true }
    } catch (error) {
      if (signal.aborted) throw error
      notes.push(`The sound pass failed, so the take keeps its rendered sound: ${error instanceof Error ? error.message : String(error)}`)
    }
    signal.throwIfAborted()
  }
  progress('Levelling the sound')
  const levelled = await (deps.level ?? levelSound)(bytes, { workspaceId: hooks.workspaceId, jobId: mediaStepId(hooks.jobId, 'level'), signal })
  signal.throwIfAborted()
  return { bytes: levelled, seconds: h3SecondsOf(frames), recipe, notes }
}
