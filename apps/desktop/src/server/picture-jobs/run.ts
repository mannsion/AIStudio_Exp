import { uuidv7 } from '~/lib/ids'
import type { ActiveImageInference, ImageInferenceConfig } from '~/lib/image-inference/config'
import { stepsFromEntries, type RunParameters } from '~/lib/image-inference/loras'
import { cutoutFromMask, cutoutFromOutline, decodeRgba, encodeRgba, redrawRegion, segmentPrepare, segmentRequest } from '~/server/cutout'
import { loadWorkflow } from '~/server/comfy/workflows'
import { createImageRuns, defaultImageRunDeps, runModels, type ImageRunDeps, type ImageRunRegistry, type ImageRunRequest } from '~/server/image-runs/runner'
import { ensureSupportStage } from '~/server/image-runs/support'
import { checkDeclared, planContextOf, planEditRun, planEnhanceRun, planGenerate, resultOf, sentParameters, type Prepared } from './plan'
import { workingSource } from './source'
import type { CutoutJob, EditJob, EnhanceJob, GenerateJob, PictureHooks, PictureJob, PictureResult } from './types'

/**
 * Runs a picture job: resolves the active image inference for the job's engine, model and LoRAs,
 * plans the run (./plan.ts), has the engine's files fetched (the shared runner's `prepare`, after a move's own stages),
 * runs the workflow through the shared image runner as a run of the caller's owner, and hands the finished PNG to the
 * caller's `save`, which returns the picture it kept so the runner reads it with vision as its last step. The run's progress
 * reaches the caller through its `progress` hook (the runner announces nothing of its own here); a cancel is the caller's
 * signal. Resolves with the recipe the run followed; rejects with the engine's own words when it fails.
 */
export type PictureJobDeps = {
  /** The active image inference of a config (default: the agent docs' prompting over the installed Weightroom models and the workflows' defaults). */
  inference: (config: ImageInferenceConfig) => Promise<ActiveImageInference>
  /** The model an engine line runs when none is named (default: the line's default among the installed models). */
  lineModel: (engine: string, preset: string) => Promise<string | null>
  /** The parameter names a workflow declares (default: read from its template). */
  declared: (workflow: string) => Promise<ReadonlySet<string>>
  /** The shared runner's deps and registry. */
  runs: ImageRunDeps
  registry: ImageRunRegistry
  /** Waits for one stage of `models/comfyui.json` (default `ensureSupportStage`). */
  stage: typeof ensureSupportStage
}

/** The deps the app runs with: everything resolved when first needed, so importing this module costs nothing. */
export function defaultPictureDeps(registry: ImageRunRegistry): PictureJobDeps {
  return {
    inference: async (config) => {
      const [{ resolveActiveImageInference }, { agentDocStore }] = await Promise.all([import('~/server/image-inference/active'), import('~/server/agent-docs/store')])
      return await resolveActiveImageInference(config, await agentDocStore.load())
    },
    lineModel: async (engine, preset) => {
      const [{ lineDefaultModel }, { imageModelCatalog }, { agentDocStore }] = await Promise.all([import('~/lib/image-inference/lines'), import('~/server/image-inference/catalog'), import('~/server/agent-docs/store')])
      return lineDefaultModel((await agentDocStore.load()).prompting, { engine, preset }, await imageModelCatalog(engine))
    },
    declared: async (workflow) => new Set(Object.keys((await loadWorkflow(workflow)).parameters)),
    runs: defaultImageRunDeps,
    registry,
    stage: ensureSupportStage,
  }
}

/** A run's progress as the page shows it: none while the runner has no count. */
const progressOf = (progress: { value: number; max: number; unit?: 'bytes' } | null) => progress && progress.max > 0 ? progress : null

export function createPictureRunner(deps: PictureJobDeps) {
  /** The model a generation runs: the one named, else its line's default, else the engine's own (an empty name). */
  async function modelOf(job: GenerateJob): Promise<string> {
    if (job.model) return job.model
    return job.preset ? await deps.lineModel(job.engine, job.preset) ?? '' : ''
  }

  /** What each kind of job asks the inference for: generation its engine's choice, edits and enhancing the edit engine's model and LoRAs. */
  async function configOf(job: GenerateJob | EditJob | EnhanceJob): Promise<ImageInferenceConfig> {
    if (job.op === 'generate') {
      return {
        engine: job.engine, model: await modelOf(job), loras: job.loras ?? [], vae: job.vae === undefined ? '' : job.vae, textEncoder: job.textEncoder ?? '', clipSkip: null, steps: job.steps ?? null,
        refine: job.refine ?? null, face: job.face ?? null, sampler: job.sampler ?? null, scheduler: job.scheduler ?? null, cfg: job.cfg ?? null, edit: { use: 'generation' },
      }
    }
    return {
      engine: job.engine, model: job.model ?? '', loras: stepsFromEntries(job.op === 'edit' ? job.loras ?? [] : []), vae: '', textEncoder: job.op === 'edit' ? job.textEncoder ?? '' : '', clipSkip: null, steps: job.op === 'edit' ? job.steps ?? null : null,
      refine: null, face: null, ...job.op === 'edit' ? { sampler: job.sampler ?? null, scheduler: job.scheduler ?? null, cfg: job.cfg ?? null, negative: job.negative ?? null } : {}, edit: { use: 'generation' },
    }
  }

  /** The finished edit with only its masked region kept: the original shows through everywhere else. */
  function pasteRegion(original: Uint8Array, edited: Uint8Array, mask: Uint8Array): Uint8Array {
    const before = decodeRgba(original)
    const after = decodeRgba(edited)
    const region = decodeRgba(mask)
    if (!before || !after || !region) throw new Error('The picture, the mask and the result must be PNG pictures for a region to be redrawn.')
    return encodeRgba(redrawRegion(before, after, region, Math.max(1, Math.round(Math.max(after.width, after.height) * 0.004))))
  }

  /** Runs `request` as the caller's owner and follows it to its end; the run's outcome is read from the finished job. */
  async function follow(runs: ReturnType<typeof createImageRuns>, request: ImageRunRequest, hooks: PictureHooks, failure: string): Promise<void> {
    const { signal } = hooks
    const stop = () => { void runs.cancel(hooks.ownerId) }
    signal.addEventListener('abort', stop, { once: true })
    try {
      const started = await runs.start(request)
      // stopped while the run was being started: it is live now, so it is stopped like any other
      if (signal.aborted) await runs.cancel(hooks.ownerId)
      const finished = await started.finished
      if (finished.phase === 'cancelled') throw new DOMException('Cancelled', 'AbortError')
      if (finished.phase === 'error') throw new Error(finished.error ?? failure)
    } finally {
      signal.removeEventListener('abort', stop)
    }
  }

  /** The runner for one run: the caller's workspace and policies, its progress hook for announcements, `prepare` for the files it needs. */
  const runnerFor = (hooks: PictureHooks, prepare: NonNullable<ImageRunDeps['prepare']>) => createImageRuns({
    ...deps.runs, workspaceId: () => hooks.workspaceId, policies: async () => hooks.policies,
    announce: (_workspace, job) => hooks.progress(job.stage, progressOf(job.progress)), prepare,
  }, deps.registry)

  /** The run itself: submitted as the caller's owner, followed to its end, the PNG saved by the caller. */
  async function runPrepared(prepared: Prepared, hooks: PictureHooks, job: PictureJob): Promise<PictureResult> {
    const { signal } = hooks
    checkDeclared(prepared, await deps.declared(prepared.workflow))
    // pictures travel inside Conductor's job request: none is sent bigger than the run works with
    const images: Record<string, { name: string; bytes: Uint8Array }> = {}
    for (const [name, picture] of Object.entries(prepared.images)) images[name] = await workingSource(picture, prepared.cover)
    signal.throwIfAborted()
    const outcome: { result: PictureResult | null } = { result: null }
    // a move's stages first (its LoRA, the upscaler), then the engine's own files and the model's converted copy
    const runs = runnerFor(hooks, async (input, runSignal, report) => {
      for (const stage of prepared.stages) {
        report({ stage: 'Fetching models', progress: null })
        await deps.stage(prepared.stageLabel, stage, runSignal, (value) => report({ stage: 'Fetching models', progress: progressOf(value.progress) }))
      }
      return prepared.engineFiles ? await deps.runs.prepare?.(input, runSignal, report) : {}
    })
    await follow(runs, {
      ownerId: hooks.ownerId,
      preview: hooks.preview,
      // a fresh output id per run: Conductor answers a job id it has seen with that job, so a re-run would hand back the first picture
      outputId: `${hooks.ownerId}.${uuidv7()}`,
      kind: prepared.kind === 'generate' ? 'generate' : 'edit',
      models: runModels(sentParameters(prepared)),
      input: async () => ({ workflow: prepared.workflow, parameters: { ...sentParameters(prepared), ...images } }),
      complete: async (png: Uint8Array, recorded: RunParameters) => {
        const final = prepared.mask && job.op === 'edit' ? pasteRegion(job.image.bytes, png, prepared.mask.bytes) : png
        outcome.result = resultOf(prepared, recorded)
        return await hooks.save(final, outcome.result)
      },
      // the outcome is read from the finished run; nothing is recorded here
      fail: async () => {},
    }, hooks, 'The run failed and the engine gave no reason.')
    if (!outcome.result) throw new Error('The run ended without a picture.')
    return outcome.result
  }

  /** An object lifted out of a picture: a vision outline is filled at once, a phrase is found by SAM 3.1 in an image run of its own. */
  async function cutout(job: CutoutJob, hooks: PictureHooks): Promise<PictureResult> {
    const phrase = job.phrase?.trim() ?? ''
    const cutResult = (workflow: string, box: PictureResult['box']): PictureResult => ({
      kind: 'cutout', engine: workflow === 'forge-features' ? 'sam-3.1' : 'vision', workflow, prompt: phrase, seed: 0, models: [], loras: [], box,
      params: { ...phrase ? { phrase } : {}, ...box ? { box: `${box.x},${box.y},${box.width},${box.height}` } : {} },
    })
    if (job.outline?.length) {
      hooks.progress('Cutting out the outline')
      const cut = cutoutFromOutline(job.image.bytes, job.outline)
      const result = cutResult('vision-outline', cut.box)
      await hooks.save(cut.png, result)
      return result
    }
    if (!phrase) throw new Error('Say what to cut out: a phrase for SAM 3.1 ("the lamp") or an object of the picture\'s vision reading.')
    const outcome: { result: PictureResult | null } = { result: null }
    await follow(runnerFor(hooks, segmentPrepare(undefined, deps.stage)), segmentRequest({
      ownerId: hooks.ownerId, outputId: `${hooks.ownerId}.${uuidv7()}`, image: await workingSource(job.image, null), phrase, threshold: hooks.policies.studio.dissect.threshold,
      complete: async (mask) => {
        hooks.progress('Cutting out the phrase')
        const cut = cutoutFromMask(job.image.bytes, mask)
        outcome.result = cutResult('forge-features', cut.box)
        return await hooks.save(cut.png, outcome.result)
      },
      fail: async () => {},
    }), hooks, 'SAM 3.1 failed and gave no reason.')
    if (!outcome.result) throw new Error('The cutout ended without a picture.')
    return outcome.result
  }

  return {
    /** Plans and runs one picture job to its saved result. */
    async run(job: PictureJob, hooks: PictureHooks): Promise<PictureResult> {
      hooks.signal.throwIfAborted()
      if (job.op === 'cutout') return await cutout(job, hooks)
      hooks.progress('Planning the picture')
      const inference = await deps.inference(await configOf(job))
      hooks.signal.throwIfAborted()
      const context = planContextOf(hooks.policies)
      const prepared = job.op === 'generate' ? planGenerate(inference, job, context) : job.op === 'edit' ? planEditRun(inference, job, context) : planEnhanceRun(inference, job, context)
      return await runPrepared(prepared, hooks, job)
    },
  }
}

export type PictureRunner = ReturnType<typeof createPictureRunner>
