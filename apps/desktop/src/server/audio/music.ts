import type { AudioEngine } from '~/lib/engines/types'
import type { MusicRecipe, MusicRequest, MusicTuning } from '~/lib/audio/types'
import { currentAgentTurn } from '../agents/turn-context'
import { runWorkflow } from '../comfy/run'
import { loadWorkflow, type WorkflowValue } from '../comfy/workflows'
import type { SupportProgress } from '../image-runs/support'

/**
 * The MiniMax Music 3 runner (Video › Scratch's songs): one song from a caption and lyrics, from the engine's files to the audio
 * file ComfyUI wrote. Modelled on `runH3Clip` (`src/server/video/h3.ts`): the engine's files are fetched first, a chosen
 * checkpoint runs as its INT8 ConvRot copy when the engine converts, and the workflow runs on the image engine's lane (the
 * video container is not needed for a song). The workflow is `minimax-music3`; the song is kept as ComfyUI wrote it.
 */

/** The catalog id of the music engine. */
export const MUSIC_ENGINE = 'minimax-music3'

export type MusicRunHooks = {
  workspaceId: string
  jobId: string
  parentId?: string | null
  signal: AbortSignal
  progress: (stage: string, progress?: { value: number; max: number } | null) => void
}

export type MusicRunDeps = {
  /** The music engine's declaration: its workflow, stages, sampling and lengths. */
  declaration?: () => Promise<AudioEngine>
  /** Waits for the engine's files: its support stage and the given stages of `models/comfyui.json`, downloading what is missing. */
  support?: (stages: readonly string[], signal: AbortSignal, report: (progress: SupportProgress) => void) => Promise<void>
  /** Readies a chosen checkpoint (default: `ensureModelCopy` of the image-run support): waits for its INT8 ConvRot copy when it needs one and answers the loader name to submit. */
  copy?: (name: string, options: { signal: AbortSignal; report: (progress: SupportProgress) => void }) => Promise<string>
  run?: typeof runWorkflow
  /** The lane and service a song runs with (default: a song is any-card work, so lane and service are both `comfyui`). */
  engine?: () => Promise<{ lane: 'comfyui' | 'comfyui-video'; service: 'comfyui' | 'comfyui-video' }>
}

const defaultDeclaration = async () => {
  const [{ engineRegistry }, { readCatalog }] = await Promise.all([import('~/lib/engines'), import('~/server/catalog/store')])
  return engineRegistry(await readCatalog()).audioDeclaration(MUSIC_ENGINE)
}

const defaultSupport: NonNullable<MusicRunDeps['support']> = async (stages, signal, report) => {
  const { ensureEngineSupport } = await import('~/server/image-runs/support')
  await ensureEngineSupport(MUSIC_ENGINE, { stages, signal, report })
}

const defaultCopy: NonNullable<MusicRunDeps['copy']> = async (name, options) => {
  const { ensureModelCopy } = await import('~/server/image-runs/support')
  return await ensureModelCopy(MUSIC_ENGINE, name, options)
}

const defaultEngine = async () => ({ lane: 'comfyui' as const, service: 'comfyui' as const })

/** A run reports the engine's waits in plain words. */
const plainStage = (stage: string) => /^(queued|starting the image engine)/i.test(stage) ? 'Waiting for the image engine' : stage

const EXTENSIONS: Record<string, string> = { 'audio/flac': 'flac', 'audio/ogg': 'ogg', 'audio/wav': 'wav', 'audio/mpeg': 'mp3' }

/** A song's length in seconds as the engine allows it: within its bounds (the model may still end the song earlier). */
export const musicSeconds = (engine: Pick<AudioEngine, 'seconds'>, seconds: number) => Math.min(engine.seconds.max, Math.max(engine.seconds.min, seconds))

/**
 * Runs one song: fetches the engine's support files (and its own model when none is chosen), runs a chosen model as its
 * converted copy, then `runWorkflow` on the image lane with the request's caption, lyrics, clamped seconds and seed over the
 * engine's sampling (the tuning's steps and cfg win). Progress is in plain stages ("Fetching models", "Waiting for the image
 * engine", then the workflow's own: "Writing the song's plan", "Sampling", "Decoding the song"). The caller saves the bytes.
 */
export async function runMusic(input: { request: MusicRequest; tuning: MusicTuning }, hooks: MusicRunHooks, deps: MusicRunDeps = {}): Promise<{ bytes: Uint8Array; ext: string; mime: string; recipe: MusicRecipe }> {
  const { request, tuning } = input
  const { signal, progress } = hooks
  signal.throwIfAborted()
  const engine = await (deps.declaration ?? defaultDeclaration)()
  const seconds = musicSeconds(engine, request.seconds)
  const steps = tuning.steps ?? engine.sampling.steps
  const cfg = tuning.cfg ?? engine.sampling.cfg

  // the engine's support files always, its own model only when the song names none
  const stages = [engine.supportStage, ...tuning.model ? [] : [engine.modelStage]].filter((stage): stage is string => Boolean(stage))
  const fetching = (value: SupportProgress) => progress('Fetching models', value.progress && value.progress.max > 0 ? { value: value.progress.value, max: value.progress.max } : null)
  progress('Fetching models', null)
  await (deps.support ?? defaultSupport)(stages, signal, fetching)
  signal.throwIfAborted()

  // a chosen bf16, fp16 or fp8 checkpoint runs as its INT8 ConvRot copy, made once ("Converting …" with its progress)
  const loader = tuning.model
    ? await (deps.copy ?? defaultCopy)(tuning.model, { signal, report: (value) => progress(value.stage, value.progress && value.progress.max > 0 ? { value: value.progress.value, max: value.progress.max } : null) })
    : null
  signal.throwIfAborted()

  const lane = await (deps.engine ?? defaultEngine)()
  const params: Record<string, WorkflowValue> = {
    caption: request.caption, lyrics: request.lyrics, seconds, seed: request.seed,
    steps, cfg, sampler: engine.sampling.sampler, scheduler: engine.sampling.scheduler, encoder_cfg: engine.sampling.encoderCfg, top_k: engine.sampling.topK,
    ...loader ? { model: loader } : {},
  }
  const { bytes, mime } = await (deps.run ?? runWorkflow)({
    lane: lane.lane, service: lane.service, workspaceId: hooks.workspaceId, jobId: hooks.jobId, parentId: hooks.parentId ?? currentAgentTurn(), output: 'audio', signal,
    workflow: engine.workflows.generate, params, images: {},
    onProgress: (value) => progress(plainStage(value.stage), { value: value.value, max: value.max }),
  })
  signal.throwIfAborted()
  // the model the song names, else the workflow's own default
  const model = tuning.model ?? String((await loadWorkflow(engine.workflows.generate)).parameters.model?.default ?? '')
  const recipe: MusicRecipe = { model, steps, cfg, sampler: engine.sampling.sampler, scheduler: engine.sampling.scheduler, encoderCfg: engine.sampling.encoderCfg, topK: engine.sampling.topK, seconds }
  return { bytes, ext: EXTENSIONS[mime] ?? 'mp3', mime, recipe }
}
