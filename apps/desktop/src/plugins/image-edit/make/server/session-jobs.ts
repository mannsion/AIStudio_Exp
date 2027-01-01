import type { ImageJob } from '~/lib/image-runs/types'
import { uuidv7 } from '~/lib/ids'
import { inferenceProblem, generationSizes, resolveImageSize, type ActiveImageInference } from '~/lib/image-inference/config'
import { agentDocStore } from '~/server/agent-docs/store'
import { editOutput, editsTakeReferences, type EditSizeRequest, type ImageEditInput, planDetail, planEdit, planGeneration } from '~/lib/image-inference/plan'
import { detailBounds, type DetailBounds, type DetailRequest } from '~/lib/image-inference/detail'
import type { ImageControl } from '~/lib/image-inference/control'
import type { LayoutElement } from '~/lib/image-inference/layout'
import { controlNeedsPicture, controlNotes, withoutControlNotes } from '~/lib/image-inference/control-plan'
import { recipeNotes, withoutRecipeNotes } from '~/lib/image-inference/recipe'
import type { ImageBrief, ImageOrigin, ImageSession, ScratchImageMetadata } from '~/plugins/image-edit/make/contracts/types'
import type { WorkflowValue } from '~/server/comfy/workflows'
import { createImageRuns, defaultImageRunDeps, type ImageRunDeps, runModels } from '~/server/image-runs/runner'
import { modelPolicyEnforcer } from '~/server/models-policy/enforce'
import { processSingleton } from '~/server/process-singleton'
import { beforeWorkspaceChange } from '~/server/workspaces/session'
import { imageSessionStore, type ImageSessionStore } from '~/plugins/image-edit/make/server/session-store'
import { appSetupDeps, scopeView, sessionInference, sessionSize } from '~/plugins/image-edit/make/server/session-setup'
import type { AppPolicies } from '~/lib/policies/schema'
import { runPicture, type RunSource } from '~/plugins/image-edit/make/domain/picture'

/**
 * One ComfyUI run per image session at a time, started by the image agent's
 * tools or by gallery actions (replay, variation). Every run is recorded as an
 * image (metadata.json, status running) before it is submitted; a run that
 * ends without an image leaves nothing behind. New generations and edits run
 * on the given image inference (the agent's engine, model and LoRA; the
 * default engine when none is given); replays and variations reuse what the
 * original recorded.
 */
export type ScratchRunRequest =
  | {
    kind: 'generate'; sessionId: string; prompt: string; negative?: string; label: string; tags: string[]; origin: ImageOrigin
    width?: number; height?: number; steps?: number; seed?: number | null; clipSkip?: number | null; inference?: ActiveImageInference
    /** ControlNet: runs the engine's control workflow; `controlImageId` is the session image a picture source preprocesses or draws from. */
    control?: ImageControl; controlImageId?: string
    /** Where each thing goes (engines with a `layout`): `prompt` is the caption citing each element as `{{0}}`, `{{1}}`…. */
    layout?: LayoutElement[] | null
    /** A detail pass last (detail.ts): one body region redrawn from its own prompt; `detailReferenceId` the session image whose shape it takes. */
    detail?: Omit<DetailRequest, 'reference'>; detailReferenceId?: string
  }
  /**
   * `referenceImageId`: a second image of this session the edit takes from ("image 2"); `output`: the size and shape it
   * comes out at (editOutput: left out, the source's shape at the engine's own size).
   */
  | {
    kind: 'edit'; sessionId: string; sourceImageId: string; referenceImageId?: string; output?: EditSizeRequest
    edit: ImageEditInput; label: string; tags: string[]; origin: ImageOrigin; inference?: ActiveImageInference
    /** `edit.control`'s picture source: a session image (see the generate request). */
    controlImageId?: string
  }
  /**
   * A detail redraw of a finished image (detail.ts): one body region of `sourceImageId` redrawn from its own prompt on the
   * session's generation engine, as a new image; `detailReferenceId` the session image whose shape the region takes.
   */
  | {
    kind: 'detail'; sessionId: string; sourceImageId: string; detail: Omit<DetailRequest, 'reference'>; detailReferenceId?: string; negative?: string
    label: string; tags: string[]; origin: ImageOrigin; inference?: ActiveImageInference
  }
  /** The same prompt, settings and seed: reproduces the image. */
  | { kind: 'replay'; sessionId: string; imageId: string }
  /** The same prompt and settings with a new seed. */
  | { kind: 'variation'; sessionId: string; imageId: string }

/** The image inference a session's run uses, by session (the default: its effective setup, sessionInference). */
export type ScratchJobDeps = ImageRunDeps & { store: ImageSessionStore; inference: (sessionId: string) => Promise<ActiveImageInference> }

/** A record a run makes: generated or edited (an upload has no run). */
type RunMetadata = ScratchImageMetadata & { operation: 'generate' | 'edit' }

/** A control run records the session image its picture is (a note, never sent to the workflow). */
function withControlSource(parameters: RunMetadata['parameters'], control: ImageControl | undefined, imageId: string | undefined): RunMetadata['parameters'] {
  if (!control || !controlNeedsPicture(control)) return parameters
  if (!imageId) throw new Error('A control from a picture needs the session image to use as the control picture.')
  return { ...parameters, control_source: imageId }
}

/** A detail pass or redraw held to a reference records the session image the reference is (a note, never sent to the workflow). */
function withDetailSource(parameters: RunMetadata['parameters'], imageId: string | undefined): RunMetadata['parameters'] {
  return imageId ? { ...parameters, detail_source: imageId } : parameters
}

/** `size` is the session's own effective size (sessionSize), null for Auto (the model's native size). */
/** The images of the session a run reads (the one an edit changes, its reference, a control picture) with their labels, for the new image's lineage. */
async function runSources(store: ImageSessionStore, sessionId: string, entries: readonly { imageId: string | null | undefined; how: RunSource['how'] }[]): Promise<RunSource[]> {
  const sources: RunSource[] = []
  for (const { imageId, how } of entries) {
    if (!imageId || sources.some((source) => source.imageId === imageId)) continue
    const label = (await store.metadata(sessionId, imageId).catch(() => null))?.label ?? `Image ${imageId.slice(0, 8)}`
    sources.push({ imageId, label, how })
  }
  return sources
}

/** The user's guidance an agent image was made under (metadata `origin.brief`): concept, rules with their source, the task's goal. */
async function briefOf(store: ImageSessionStore, session: ImageSession): Promise<ImageBrief> {
  const view = await scopeView(store, { kind: 'session', id: session.id }).catch(() => null)
  const rules = view?.rules.effective.map((rule) => rule.from ? `${rule.text} (from ${rule.from.label})` : rule.text) ?? []
  const task = session.task && 'goal' in session.task ? session.task.goal : null
  return { concept: session.concept ?? '', rules, goal: task || null }
}

function plan(session: ImageSession, request: ScratchRunRequest, source: ScratchImageMetadata | null, sources: readonly RunSource[], seed: () => number, labelChars: number, dimensions: AppPolicies['images']['dimensions'], size: { width: number; height: number } | null, detailLimits: DetailBounds): RunMetadata {
  const now = Date.now()
  const base = { schemaVersion: 1 as const, kind: 'scratch-image' as const, id: uuidv7(now), session: { id: session.id, name: session.name }, status: 'running' as const, image: null, error: null, createdAt: now, finishedAt: null }
  if (request.kind === 'generate') {
    const chosenSeed = request.seed === undefined ? session.settings.seed : request.seed
    const modelLabel = request.inference!.model.title ?? request.inference!.model.name ?? request.inference!.definition.label
    const { width, height } = resolveImageSize({ width: request.width, height: request.height }, size, generationSizes(request.inference!, request.control), dimensions, modelLabel)
    const run = planGeneration(request.inference!, {
      prompt: request.prompt, negative: request.negative, width, height,
      steps: request.steps, fallbackSteps: session.settings.steps, seed: chosenSeed ?? seed(), clipSkip: request.clipSkip, control: request.control, layout: request.layout, bounds: dimensions,
      detail: request.detail && { ...request.detail, reference: Boolean(request.detailReferenceId) }, detailBounds: detailLimits,
    })
    return {
      ...base, operation: 'generate', engine: request.inference!.engine, label: request.label, tags: request.tags, workflow: run.workflow, prompt: run.prompt,
      parameters: withDetailSource(withControlSource(run.parameters, request.control, request.controlImageId), request.detailReferenceId), loraTree: request.inference!.loraTree, sourceImageId: null, replayOf: null, variationOf: null, origin: request.origin,
      picture: runPicture('generate', session.id, sources, now),
    } satisfies RunMetadata
  }
  if (request.kind === 'detail') {
    if (source?.status !== 'complete' || !source.image) throw new Error('Choose a finished image to redraw.')
    const run = planDetail(request.inference!, { detail: { ...request.detail, reference: Boolean(request.detailReferenceId) }, seed: seed(), negative: request.negative, bounds: detailLimits })
    return {
      ...base, operation: 'edit', engine: request.inference!.engine, label: request.label, tags: request.tags, workflow: run.workflow, prompt: run.prompt,
      parameters: withDetailSource(run.parameters, request.detailReferenceId), loraTree: request.inference!.loraTree, sourceImageId: source.id, referenceImageId: null,
      replayOf: null, variationOf: null, origin: request.origin, picture: runPicture('edit', session.id, sources, now),
    } satisfies RunMetadata
  }
  if (request.kind === 'edit') {
    if (source?.status !== 'complete' || !source.image) throw new Error('Choose a finished image to edit.')
    // a session's edit always comes out at a size of its own choosing: never stuck at a small pasted picture's size
    const size = { width: source.image.width, height: source.image.height }
    const output = editOutput(request.inference!.edit, size, request.output ?? {}, dimensions)
    const run = planEdit(request.inference!, { ...request.edit, seed: seed(), size, output })
    return {
      ...base, operation: 'edit', engine: request.inference!.edit.engine, label: request.label, tags: request.tags, workflow: run.workflow, prompt: run.prompt,
      parameters: withControlSource(run.parameters, request.edit.control, request.controlImageId), loraTree: request.inference!.edit.loraTree, sourceImageId: source.id, referenceImageId: request.referenceImageId ?? null,
      replayOf: null, variationOf: null, origin: request.origin, picture: runPicture('edit', session.id, sources, now),
    } satisfies RunMetadata
  }
  if (source?.status !== 'complete') throw new Error('That image is no longer in this session.')
  if (source.operation === 'upload') throw new Error('An uploaded image has no recipe to repeat. Edit it instead.')
  // Repeating an edit starts from the same source image again (loaded with the run).
  const replay = request.kind === 'replay'
  return {
    ...base, operation: source.operation, engine: source.engine, label: replay ? `Replay · ${source.label}`.slice(0, labelChars) : `Variation · ${source.label}`.slice(0, labelChars),
    tags: source.tags, workflow: source.workflow, prompt: source.prompt,
    // A replay reuses the exact seed; a variation draws a new one.
    parameters: replay ? { ...source.parameters } : { ...source.parameters, seed: seed() },
    sourceImageId: source.sourceImageId, referenceImageId: source.referenceImageId ?? null, replayOf: replay ? source.id : null, variationOf: replay ? null : source.id,
    origin: { by: 'user', action: request.kind }, picture: runPicture(source.operation, session.id, sources, now),
  } satisfies RunMetadata
}

export function createScratchJobs(deps: ScratchJobDeps, registry?: Parameters<typeof createImageRuns>[1]) {
  const runs = createImageRuns(deps, registry)
  // A session is only ever left with a stale "running" image by a restart that happened before
  // this process started; once checked here, there is nothing left to interrupt until this
  // process (and its in-memory job registry) restarts again.
  const interruptChecked = new Set<string>()

  return {
    /** Record the image as running and start the run; `finished` settles when it ends (never rejects). */
    async start(request: ScratchRunRequest): Promise<{ job: ImageJob; finished: Promise<ImageJob> }> {
      const [store, policies] = await Promise.all([deps.store.capture(), deps.policies()])
      if ((request.kind === 'generate' || request.kind === 'edit' || request.kind === 'detail') && !request.inference) request = { ...request, inference: await deps.inference(request.sessionId) }
      if (runs.running(request.sessionId)) throw new Error('This session is already making an image. Wait for it or stop it first.')
      const session = await store.get(request.sessionId)
      if (!session) throw new Error('This image session no longer exists.')
      // Refused before anything is recorded: a model its line cannot run (or none installed for it), or an edit's model.
      if (request.kind === 'generate' || request.kind === 'edit' || request.kind === 'detail') {
        const problem = inferenceProblem(request.inference!, request.kind === 'edit')
        if (problem) throw new Error(problem.reason)
      }
      const control = request.kind === 'generate' ? request.control : request.kind === 'edit' ? request.edit.control : undefined
      if (control && controlNeedsPicture(control)) {
        const picture = request.kind === 'generate' || request.kind === 'edit' ? request.controlImageId : undefined
        if (!picture) throw new Error('A control from a picture needs the session image to use as the control picture.')
        if ((await store.metadata(request.sessionId, picture))?.status !== 'complete') throw new Error('The control picture is not a finished image of this session.')
      }
      const detailReference = request.kind === 'generate' || request.kind === 'detail' ? request.detailReferenceId : undefined
      if (detailReference && (await store.metadata(request.sessionId, detailReference))?.status !== 'complete') throw new Error('The detail reference is not a finished image of this session.')
      const sourceId = request.kind === 'edit' || request.kind === 'detail' ? request.sourceImageId : request.kind === 'generate' ? null : request.imageId
      const source = sourceId ? await store.metadata(request.sessionId, sourceId) : null
      if (request.kind === 'edit' && request.referenceImageId) {
        if (!editsTakeReferences(request.inference!)) throw new Error(`${request.inference!.edit.definition.label} edits cannot take a reference image.`)
        if (request.referenceImageId === request.sourceImageId) throw new Error('The reference is the image being edited; pass another image as reference.')
        const reference = await store.metadata(request.sessionId, request.referenceImageId)
        if (reference?.status !== 'complete') throw new Error('The reference is not a finished image of this session.')
      }
      const size = request.kind === 'generate' ? await sessionSize(store, request.sessionId) : null
      const sources = await runSources(store, request.sessionId, request.kind === 'generate' ? [{ imageId: request.controlImageId, how: 'reference' }, { imageId: request.detailReferenceId, how: 'reference' }]
        : request.kind === 'edit' ? [{ imageId: request.sourceImageId, how: 'edited' }, { imageId: request.referenceImageId, how: 'reference' }, { imageId: request.controlImageId, how: 'reference' }]
        : request.kind === 'detail' ? [{ imageId: request.sourceImageId, how: 'edited' }, { imageId: request.detailReferenceId, how: 'reference' }]
        : [{ imageId: source?.sourceImageId, how: 'edited' }, { imageId: source?.referenceImageId, how: 'reference' }])
      const planned = plan(session, request, source, sources, deps.seed, policies.validation.labelChars, policies.images.dimensions, size, detailBounds(policies))
      // what the user asked the agent for travels with the image: the session's concept, the rules in force, the task's goal
      const meta = planned.origin.by === 'agent' ? { ...planned, origin: { ...planned.origin, brief: await briefOf(store, session) } } : planned
      // Refused before anything is recorded when it names a model the NSFW setting hides.
      const models = runModels(meta.parameters)
      await runs.admit(models)
      await store.beginImage(meta)
      return await runs.start({
        ownerId: session.id, outputId: meta.id, kind: meta.operation, models,
        input: async () => {
          // The recipe's basis is a run note, not a workflow parameter: kept with the image, never submitted.
          const parameters: Record<string, WorkflowValue> = withoutControlNotes(withoutRecipeNotes({ ...meta.parameters }))
          const { control_source: controlSource, detail_source: detailSource } = controlNotes(meta.parameters)
          if (controlSource) {
            const bytes = await store.readImage(session.id, controlSource)
            if (!bytes) throw new Error('The control picture is no longer in this session.')
            parameters.control_image = { name: `${controlSource}.png`, bytes }
          }
          if (detailSource) {
            const bytes = await store.readImage(session.id, detailSource)
            if (!bytes) throw new Error('The detail reference is no longer in this session.')
            parameters.detail_reference = { name: `${detailSource}.png`, bytes }
          }
          if (meta.sourceImageId) {
            const bytes = await store.readImage(session.id, meta.sourceImageId)
            if (!bytes) throw new Error('The source image is no longer in this session.')
            parameters.image = { name: `${meta.sourceImageId}.png`, bytes }
          }
          if (meta.referenceImageId) {
            const bytes = await store.readImage(session.id, meta.referenceImageId)
            if (!bytes) throw new Error('The reference image is no longer in this session.')
            parameters.reference = { name: `${meta.referenceImageId}.png`, bytes }
          }
          return { workflow: meta.workflow, parameters }
        },
        complete: (png, recorded) => store.completeImageSaved(session.id, meta.id, png, { ...recorded, ...recipeNotes(meta.parameters), ...controlNotes(meta.parameters) }),
        fail: async (status, error) => { await store.failImage(session.id, meta.id, status, error) },
      }).catch(async (error) => {
        await store.failImage(session.id, meta.id).catch(() => {})
        throw error
      })
    },
    async get(sessionId: string): Promise<ImageJob | null> {
      const job = runs.get(sessionId)
      if (job) return job
      // An image still marked running without a live job was cut off by a process restart: try
      // reconnecting to its Conductor job (stable `<sessionId>:<imageId>` id) before interrupting it.
      if (!interruptChecked.has(sessionId)) {
        const index = await deps.store.catalog(sessionId).catch(() => [])
        const runningEntry = index.find((entry) => entry.status === 'running')
        const runningMeta = runningEntry ? await deps.store.metadata(sessionId, runningEntry.id).catch(() => null) : null
        if (runningMeta?.status === 'running' && runningMeta.operation !== 'upload') {
          const reattached = await runs.reattach({
            ownerId: sessionId, outputId: runningMeta.id, kind: runningMeta.operation,
            input: async () => ({ workflow: runningMeta.workflow, parameters: {} }),
            complete: (png, recorded) => deps.store.completeImageSaved(sessionId, runningMeta.id, png, { ...runningMeta.parameters, ...recorded }),
            fail: async (status, error) => { await deps.store.failImage(sessionId, runningMeta.id, status, error) },
          }, runningMeta.parameters)
          if (reattached) return reattached.job
        }
        interruptChecked.add(sessionId)
        try { await deps.store.interruptRunning(sessionId) } catch (error) { interruptChecked.delete(sessionId); throw error }
      }
      return job
    },
    cancel: (sessionId: string) => runs.cancel(sessionId),
    /** Whether the session is making an image now. */
    running: (sessionId: string) => runs.running(sessionId),
    cancelAll: (reason?: string, workspaceId?: string) => runs.cancelAll(reason, workspaceId),
    cancelBlocked: (...args: Parameters<typeof runs.cancelBlocked>) => runs.cancelBlocked(...args),
    list: () => runs.list(),
  }
}

export const scratchJobs = createScratchJobs(
  { ...defaultImageRunDeps, store: imageSessionStore, inference: async (sessionId) => sessionInference(imageSessionStore, sessionId, await agentDocStore.load(), await appSetupDeps()) },
  processSingleton('images.imageRuns', () => new Map()),
)

// Runs write into the open workspace: stop them before it changes or locks.
beforeWorkspaceChange((storeId) => scratchJobs.cancelAll('The workspace closed.', storeId))

// The workspace turned NSFW off: stop its runs on now-hidden models.
modelPolicyEnforcer.onBlocked('image-make', (workspaceId, blocked) => scratchJobs.cancelBlocked(workspaceId, blocked))
