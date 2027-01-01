import { currentAgentTurn } from '../agents/turn-context'
import type { ImageJob, RunOutput, RunOutputKind } from '../../lib/image-runs/types'
import { cancelComfyJob, checkComfy, type ComfyJobRecord, type PreviewFrame, fetchComfyOutput, followComfyJob, isWorkflowImage, submitComfyJob, uploadMarker } from '../comfy/client'
import { loadWorkflow, randomSeed, resolveGraph, resolveParameters, type WorkflowValue } from '../comfy/workflows'
import type { AppPolicies } from '../../lib/policies/schema'
import { readPolicies } from '../policies/store'
import { activeWorkspace } from '../workspaces/session'
import { modelPolicyEnforcer, type BlockedCheck } from '../models-policy/enforce'
import { publish } from '../events/bus'
import { ensureEngineSupport, type SupportProgress } from './support'
import { lorasOfParameters, type RunParameters } from '../../lib/image-inference/loras'
import type { FileStore } from '../storage/file-store'

/**
 * Runs one ComfyUI image workflow per owner (a hero or an image session) and
 * tracks it for the UI. Features decide what to run and where the result goes;
 * this module only executes: load the inputs, submit once to Conductor's
 * comfyui job lane (any card; infrastructure/conductor/server/jobs/), follow progress,
 * collect the single output and hand it back. Cancelling aborts the job.
 *
 * The job id is stable (`<ownerId>:<outputId>`), so Conductor's idempotent
 * submit doubles as reconnection after a restart: `reattach` follows an
 * already-submitted job instead of submitting again. `execute`'s outcome
 * handling (collect on done, fail on failed/cancelled, retryable on a
 * Conductor-side problem) is shared by both paths.
 */
export type ImageRunDeps = {
  workspaceId: () => string
  policies: () => Promise<AppPolicies>
  loadWorkflow: typeof loadWorkflow
  seed: () => number
  /** Refusal reason for a run naming these image model/LoRA/VAE loader names (the NSFW policy), or null. */
  admit?: (models: readonly string[]) => Promise<string | null>
  /** Start following the workspace's policy changes, so its runs on newly hidden models get cancelled. */
  watch?: (workspaceId: string) => void
  /** Announce a run's new state (the UI follows runs from these events, never by polling). */
  announce?: (workspaceId: string, job: ImageJob) => void
  /**
   * Wait until the run's engine has its files (support files, and the default model when the run names none), downloading
   * missing ones; returns the parameters submitted in place of the run's own (its model's converted copy), never recorded.
   */
  prepare?: (input: { workflow: string; parameters: Record<string, unknown> }, signal: AbortSignal, report: (progress: SupportProgress) => void) => Promise<Record<string, unknown> | void>
  /**
   * The vision step after the pictures a run saved (`complete`/`collect` returned them): analyse them and keep the result
   * into each picture's metadata (src/server/vision/). `bytes` is the picture when the run saved exactly one it already holds. An error here
   * never fails the run.
   */
  vision?: (saved: SavedImage[], options: { bytes: Uint8Array | null; workspaceId: string; signal: AbortSignal }) => Promise<void>
}

/** The loader names a `merge` parameter (the Merge Exp recipe JSON) reads: its sources' and LoRAs' files. Invalid JSON names none. */
function mergeModels(merge: unknown): string[] {
  if (typeof merge !== 'string' || !merge) return []
  try {
    const recipe = JSON.parse(merge) as { sources?: Record<string, { file?: unknown }>; loras?: { file?: unknown }[] }
    const files = [...Object.values(recipe.sources ?? {}), ...Array.isArray(recipe.loras) ? recipe.loras : []].map((item) => item?.file)
    return files.filter((file): file is string => typeof file === 'string' && file.length > 0)
  } catch { return [] }
}

/** The image model, LoRA stack, VAE and text-encoder loader names a run's workflow parameters name (and the files its merge reads). */
export function runModels(parameters: Record<string, unknown>): string[] {
  const direct = ['model', 'model_gguf', 'vae', 'text_encoder'].map((key) => parameters[key]).filter((value): value is string => typeof value === 'string' && value.length > 0)
  return [...direct, ...lorasOfParameters(parameters).map((lora) => lora.name), ...mergeModels(parameters.merge)]
}

/** Exact non-image parameters a run used, including the seed actually drawn and its LoRA stack. */
export type RecordedParameters = RunParameters

/**
 * A picture a run's `complete` or `collect` saved, and where: the runner's vision step reads it (the bytes it already has)
 * and writes its vision record into the picture's metadata (src/server/pictures finds the plugin that owns the path). Return none for outputs that
 * are not pictures (traces, files).
 */
export type SavedImage = { store: FileStore; path: string }

export type ImageRunRequest = {
  /** Sampling previews from this run, when the engine supplies them. */
  preview?: (frame: PreviewFrame) => void
  ownerId: string
  outputId: string
  kind: ImageJob['kind']
  /** Image model/LoRA/VAE loader names the run uses (runModels), checked at admission and on policy changes. */
  models?: string[]
  /** Workflow and parameters (images as bytes). Loaded inside the run, so a failure here is the run's failure. */
  input: () => Promise<{ workflow: string; parameters: Record<string, WorkflowValue> }>
  /** Already-recorded parameters to reuse when reattaching after a restart (no `input()` call happens then). */
  recorded?: () => Promise<RecordedParameters>
  /**
   * Which declared output of the workflow the run collects, and as what (default: the first, as one image). `many`
   * lets a workflow list several pictures. `traces` are capped by the studio policy's `trace.bytesMax`.
   */
  output?: { name: string; as: RunOutputKind; many?: boolean }
  /** Run on this ComfyUI worker only. Absent: any card, except a run with a `merge` parameter, which goes to `studio.merge.worker`. */
  worker?: 'comfyui' | 'comfyui-video'
  /** Persist the finished image (a run collecting one picture); returns where it was saved, for the vision step. */
  complete?: (png: Uint8Array, recorded: RecordedParameters) => Promise<SavedImage | SavedImage[] | void>
  /** Persist every output of a run that collects traces, files or several pictures, in the workflow's order; returns the pictures saved. */
  collect?: (outputs: RunOutput[], recorded: RecordedParameters) => Promise<SavedImage | SavedImage[] | void>
  /** Record that the run ended without an image. Never throws into the runner. */
  fail: (status: 'error' | 'cancelled', error: string | null) => Promise<void>
}

type ActiveRun = {
  job: ImageJob
  controller: AbortController
  jobId: string
  workspaceId: string
  /** The agent turn that started this run (a child job of it in Conductor), or null when the user started it. */
  parentId: string | null
  finished: Promise<ImageJob>
  policies: AppPolicies
  models: string[]
  /** Recorded on the output when a policy (not the user) cancelled the run. */
  cancelReason?: string
}

export type ImageRunRegistry = Map<string, ActiveRun>


/** The open workspace's id — jobs are scoped to it so a closed/switched workspace never sees another's queue. */
function currentWorkspaceId(): string {
  const active = activeWorkspace()
  if (!active) throw new Error('No workspace is open.')
  return active.storeId
}

export const defaultImageRunDeps: ImageRunDeps = {
  workspaceId: currentWorkspaceId, policies: readPolicies, loadWorkflow, seed: randomSeed,
  admit: (models) => modelPolicyEnforcer.refusal(models), watch: (workspaceId) => modelPolicyEnforcer.watch(workspaceId),
  announce: (workspaceId, job) => { publish(`workspace:${workspaceId}`, 'image.run', job) },
  prepare: (input, signal, report) => ensureEngineSupport(input, signal, report),
  vision: async (saved, options) => {
    const { attachVision } = await import('../vision')
    await attachVision(saved.map((item) => ({ ...item, ...options.bytes && saved.length === 1 && { bytes: options.bytes } })), { workspaceId: options.workspaceId, signal: options.signal })
  },
}

/** The pictures a `complete` or `collect` returned, as a list (none for the outputs that are not pictures). */
function savedImages(result: SavedImage | SavedImage[] | void): SavedImage[] {
  return result ? Array.isArray(result) ? result : [result] : []
}

function jobIdFor(ownerId: string, outputId: string): string {
  return `${ownerId}:${outputId}`
}

function describe(error: unknown, policies: AppPolicies): string {
  if (!(error instanceof Error)) return 'The run failed.'
  const cause = error.cause instanceof Error ? ` ${error.cause.message}` : ''
  return `${error.message}${cause}`.slice(0, policies.validation.errorChars)
}

export function createImageRuns(deps: ImageRunDeps, runs: ImageRunRegistry = new Map()) {
  const snapshot = (active: ActiveRun): ImageJob => structuredClone(active.job)
  const announce = (active: ActiveRun) => deps.announce?.(active.workspaceId, snapshot(active))

  /** Every output of a finished job: its bytes and companion, except `files`, which are descriptors only. */
  async function fetchOutputs(active: ActiveRun, items: readonly NonNullable<ComfyJobRecord['outputs']>[number][], as: RunOutputKind): Promise<RunOutput[]> {
    if (!items.length) throw new Error('The job returned no outputs.')
    const out: RunOutput[] = []
    for (const item of items) {
      const bytes = as === 'files' ? null : await fetchComfyOutput(active.jobId, active.workspaceId, 120_000, { index: item.index })
      const companion = item.companion ? await fetchComfyOutput(active.jobId, active.workspaceId, 120_000, { index: item.index, part: 'companion' }) : null
      out.push({ index: item.index, filename: item.filename, subfolder: item.subfolder, type: item.type, ...item.size !== undefined && { size: item.size }, bytes, companion })
    }
    return out
  }

  /** Submits fresh, or (when `existingRecorded` is given) just follows an already-submitted job. */
  async function execute(active: ActiveRun, request: ImageRunRequest, existingRecorded: RecordedParameters | null): Promise<ImageJob> {
    const { signal } = active.controller
    const job = active.job
    let recorded: RecordedParameters = existingRecorded ?? {}
    try {
      if (!existingRecorded) {
        const input = await request.input()
        const standIns = await deps.prepare?.({ workflow: input.workflow, parameters: input.parameters }, signal, ({ stage, progress }) => { job.stage = stage; job.progress = progress; announce(active) }) ?? {}
        const definition = await deps.loadWorkflow(input.workflow)
        const values = resolveParameters(definition, input.parameters, deps.seed)
        const images: { name: string; bytes: Uint8Array }[] = []
        const submitted: Record<string, WorkflowValue> = {}
        for (const [name, value] of Object.entries(values)) {
          if (isWorkflowImage(value)) { images.push({ name, bytes: value.bytes }); submitted[name] = uploadMarker(name) as unknown as WorkflowValue }
          else { submitted[name] = value; if (value !== null) recorded[name] = value }
        }
        // what the engine loads in place of the run's choice (a converted copy of its model); the record keeps the choice
        for (const [name, value] of Object.entries(standIns)) if (name in definition.parameters) submitted[name] = value as WorkflowValue
        const graph = resolveGraph(definition, submitted as Record<string, string | number | boolean | null>)
        const choice = request.output
        const output = choice ? definition.outputs[choice.name] : Object.values(definition.outputs)[0]
        if (!output) throw new Error(choice ? `Workflow '${input.workflow}' declares no output '${choice.name}'.` : `Workflow '${input.workflow}' declares no output.`)
        job.phase = 'uploading'
        job.stage = images.length ? 'Submitting with source image' : 'Submitting'
        announce(active)
        await submitComfyJob({
          jobId: active.jobId, workspaceId: active.workspaceId, parentId: active.parentId,
          graph, images,
          // each stage in plain words (policy images.stageLabels: "Encoding prompt", not the node's type)
          labels: active.policies.images?.stageLabels,
          worker: request.worker ?? (typeof input.parameters.merge === 'string' && input.parameters.merge ? active.policies.studio.merge.worker : undefined),
          output: { node: String(output.node), kind: output.kind, ...choice && { as: choice.as, ...choice.many && { many: true }, ...choice.as === 'traces' && { maxBytes: active.policies.studio.trace.bytesMax } } },
        })
      }
      job.phase = 'running'
      job.stage = 'Queued'
      announce(active)
      const record = await followComfyJob(active.jobId, active.workspaceId, signal, (progress) => {
        if (!job.running) return
        job.stage = progress.stage
        job.progress = progress.max > 0 ? { value: progress.value, max: progress.max } : null
        announce(active)
      }, request.preview)
      if (record.state === 'cancelled') throw new DOMException('Cancelled', 'AbortError')
      if (record.state === 'failed') { job.retryable = record.retryable; throw new Error(record.error ?? 'The job failed.') }
      job.phase = 'saving'
      job.progress = null
      let saved: SavedImage[] = []
      let bytes: Uint8Array | null = null
      if (request.collect) {
        job.stage = 'Saving the result'
        announce(active)
        const outputs = await fetchOutputs(active, record.outputs ?? [], request.output?.as ?? 'images')
        signal.throwIfAborted()
        saved = savedImages(await request.collect(outputs, recorded))
      } else {
        if (!request.complete) throw new Error('This run has nowhere to save its image.')
        job.stage = 'Saving the image'
        announce(active)
        const png = await fetchComfyOutput(active.jobId, active.workspaceId)
        signal.throwIfAborted()
        saved = savedImages(await request.complete(png, recorded))
        if (saved.length === 1) bytes = png
      }
      if (saved.length && deps.vision) {
        job.stage = 'Reading the picture'
        announce(active)
        // where things are in the picture is kept in its metadata; whatever goes wrong there never fails the run
        try { await deps.vision(saved, { bytes, workspaceId: active.workspaceId, signal }) } catch { /* the record says what happened */ }
      }
      job.phase = 'complete'
      job.stage = 'Done'
    } catch (error) {
      const cancelled = signal.aborted || (error instanceof DOMException && error.name === 'AbortError')
      job.phase = cancelled ? 'cancelled' : 'error'
      job.stage = cancelled ? 'Cancelled' : 'Failed'
      job.error = cancelled ? active.cancelReason ?? null : describe(error, active.policies)
      if (!cancelled && job.retryable === undefined) job.retryable = true
      await request.fail(cancelled ? 'cancelled' : 'error', job.error).catch(() => {})
    } finally {
      job.running = false
      job.finishedAt = Date.now()
      announce(active)
    }
    return snapshot(active)
  }

  async function stop(active: ActiveRun, reason: string, record = false) {
    if (record) active.cancelReason = reason
    active.controller.abort(new Error(reason))
    await cancelComfyJob(active.jobId, active.workspaceId)
    return await active.finished
  }

  /** Throws the refusal when the run names a model the workspace's policy hides. */
  async function admit(models: readonly string[] | undefined) {
    const reason = models?.length && deps.admit ? await deps.admit(models) : null
    if (reason) throw new Error(reason)
  }

  return {
    admit,
    /**
     * Start a run whose output is already recorded as running by the caller.
     * `finished` settles when it ends and never rejects.
     */
    async start(request: ImageRunRequest): Promise<{ job: ImageJob; finished: Promise<ImageJob> }> {
      if (runs.get(request.ownerId)?.job.running) throw new Error('An image is already being made here. Wait for it or stop it first.')
      await admit(request.models)
      const [policies, workspaceId] = await Promise.all([deps.policies(), Promise.resolve(deps.workspaceId())])
      deps.watch?.(workspaceId)
      const job: ImageJob = {
        id: crypto.randomUUID(), ownerId: request.ownerId, outputId: request.outputId, kind: request.kind,
        phase: 'queued', running: true, stage: 'Starting', progress: null, startedAt: Date.now(), finishedAt: null, error: null, retryable: undefined,
      }
      const active: ActiveRun = { job, controller: new AbortController(), jobId: jobIdFor(request.ownerId, request.outputId), workspaceId, parentId: currentAgentTurn(), policies, models: request.models ?? [], finished: Promise.resolve(job) }
      runs.set(request.ownerId, active)
      announce(active)
      active.finished = execute(active, request, null)
      return { job: snapshot(active), finished: active.finished }
    },
    /**
     * Reconnects to a job this process lost track of (e.g. a restart) instead of resubmitting it.
     * Caller supplies the already-recorded parameters (from the step/image metadata the workspace kept).
     * Throws if Conductor has no record of the job at all (caller then falls back to marking it interrupted).
     */
    async reattach(request: ImageRunRequest, recorded: RecordedParameters): Promise<{ job: ImageJob; finished: Promise<ImageJob> } | null> {
      if (runs.get(request.ownerId)?.job.running) return { job: snapshot(runs.get(request.ownerId)!), finished: runs.get(request.ownerId)!.finished }
      const [policies, workspaceId] = await Promise.all([deps.policies(), Promise.resolve(deps.workspaceId())])
      const jobId = jobIdFor(request.ownerId, request.outputId)
      const job: ImageJob = {
        id: crypto.randomUUID(), ownerId: request.ownerId, outputId: request.outputId, kind: request.kind,
        phase: 'running', running: true, stage: 'Reconnecting', progress: null, startedAt: Date.now(), finishedAt: null, error: null, retryable: undefined,
      }
      const active: ActiveRun = { job, controller: new AbortController(), jobId, workspaceId, parentId: null, policies, models: request.models ?? runModels(recorded), finished: Promise.resolve(job) }
      deps.watch?.(workspaceId)
      runs.set(request.ownerId, active)
      announce(active)
      active.finished = execute(active, request, recorded)
      return { job: snapshot(active), finished: active.finished }
    },
    /** The owner's latest run (running or finished), or null when none ran in this process. */
    get(ownerId: string): ImageJob | null {
      const active = runs.get(ownerId)
      return active ? snapshot(active) : null
    },
    /** Every owner's latest run (for the AI queue). */
    list(): ImageJob[] {
      return [...runs.values()].map(snapshot)
    },
    running(ownerId: string): boolean {
      return Boolean(runs.get(ownerId)?.job.running)
    },
    async cancel(ownerId: string): Promise<ImageJob | null> {
      const active = runs.get(ownerId)
      if (!active?.job.running) return active ? snapshot(active) : null
      return structuredClone(await stop(active, 'Run cancelled.'))
    },
    /**
     * Stop every running image, or (with `workspaceId`) only those belonging to one workspace — for a
     * seal/lock that must never cancel another open workspace's work.
     */
    async cancelAll(reason = 'The workspace closed.', workspaceId?: string, keep?: (active: ActiveRun) => boolean) {
      await Promise.all([...runs.values()].filter((active) => active.job.running && (workspaceId === undefined || active.workspaceId === workspaceId) && !keep?.(active)).map((active) => stop(active, reason)))
    },
    /**
     * Cancel one workspace's running images whose models `blocked` refuses (the NSFW setting turned off),
     * recording the reason on each output; stopping also cancels the Conductor job.
     */
    async cancelBlocked(workspaceId: string, blocked: BlockedCheck, keep?: (active: ActiveRun) => boolean) {
      await Promise.all([...runs.values()].flatMap((active) => {
        const reason = active.job.running && active.workspaceId === workspaceId && !keep?.(active) ? blocked(active.models) : null
        return reason ? [stop(active, reason, true)] : []
      }))
    },
    /** Wait for the owner's current run, if any. */
    async wait(ownerId: string): Promise<ImageJob | null> {
      const active = runs.get(ownerId)
      return active ? await active.finished : null
    },
  }
}

export type ImageRuns = ReturnType<typeof createImageRuns>
export { checkComfy }
