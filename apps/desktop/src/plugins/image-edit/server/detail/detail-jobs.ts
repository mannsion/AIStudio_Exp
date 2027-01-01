import type { ImageJob } from '~/lib/image-runs/types'
import { uuidv7 } from '~/lib/ids'
import { inferenceProblem, type ActiveImageInference } from '~/lib/image-inference/config'
import { CONTROL_DEFAULTS, type ImageControl } from '~/lib/image-inference/control'
import { planMove, type MovePlan, type QwenMove } from '~/lib/image-inference/moves'
import { editOutput, editsTakeReferences, planEdit, planEnhance, planKandinskyEnhance, planResize, type EditOutput, type PlannedRun } from '~/lib/image-inference/plan'
import { KANDINSKY_IMAGESR_STAGE, KANDINSKY_IMAGESR_WORKFLOW, MING_LAYER_STAGE, MING_LAYER_WORKFLOW } from '~/lib/image-inference/refine'
import { recipeNotes, withoutRecipeNotes } from '~/lib/image-inference/recipe'
import { controlNotes, withoutControlNotes } from '~/lib/image-inference/control-plan'
import type { AppPolicies } from '~/lib/policies/schema'
import { agentDocStore } from '~/server/agent-docs/store'
import type { WorkflowValue } from '~/server/comfy/workflows'
import { pngSize } from '~/server/image-runs/png'
import { createImageRuns, defaultImageRunDeps, type ImageRunDeps, type ImageRunRegistry, runModels } from '~/server/image-runs/runner'
import { ensureSupportStage } from '~/server/image-runs/support'
import { modelPolicyEnforcer } from '~/server/models-policy/enforce'
import { processSingleton } from '~/server/process-singleton'
import { beforeWorkspaceChange } from '~/server/workspaces/session'
import { DETAIL_MAX_REFERENCES, type DetailQueueState, type DetailReference, type DetailRequest, type DetailSession, type DetailVersion } from '../../contracts/detail'
import { describeSize, editSizeText, parseTarget, targetBox } from '../../domain/sizes'
import { findVersion, recordedReferences, referenceNamed, slotsFor } from '../../domain/detail'
import type { DetailEnqueue, DetailJobs, DetailStore } from '../context'
import { UPSCALER_FILES, UPSCALER_STAGE } from '../edit-jobs'
import { workingSource } from '../working-source'
import { detailInference } from './detail-setup'
import { detailStore } from './detail-store'

/**
 * The work queue of Image › Edit › Detail. Every queued version is one ComfyUI run (ownerId and outputId are the version's
 * id), and a workspace runs a few at a time (policy `edit.concurrency`), oldest first, after the request that queued them
 * has returned: the store, the policies and the workspace id of that request are captured with the queue, like Bulk's
 * (edit-jobs.ts), so a count of variations keeps running when the agent's turn is over. A version is recorded as queued
 * before it waits and as running when it starts; a planning error fails that version only, never the queue. Nothing here
 * overwrites a picture: a run's result is saved as the version it belongs to.
 */

/** The workflow that needs the 4x upscaler model before it can run (edit-jobs.ts runs the same one for Bulk). */
const ENHANCE_WORKFLOW = 'qwen-image-enhance'
/** The workflow's picture inputs for the references: `reference`, then `reference_2` … `reference_7`. */
const REFERENCE_INPUTS = ['reference', 'reference_2', 'reference_3', 'reference_4', 'reference_5', 'reference_6', 'reference_7'] as const
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

type Report = Parameters<NonNullable<ImageRunDeps['prepare']>>[2]

export type DetailJobDeps = ImageRunDeps & {
  /** The store of the request the queue is started from; the queue captures it. */
  store: DetailStore
  /** The engine a session's edits, moves and enhancements run on. */
  inference: (store: DetailStore, sessionId: string) => Promise<ActiveImageInference>
  /** Waits for the upscaler to be in Weightroom (downloading it, with progress); the default fetches the models stage. */
  upscaler?: (signal: AbortSignal, report: Report) => Promise<void>
  /** Waits for one stage of `models/comfyui.json` (a move's LoRA); the default is `ensureSupportStage`. */
  stage?: (label: string, stage: string, signal: AbortSignal, report: Report) => Promise<void>
  /** The edit a move runs; the shared recipe (lib/image-inference/moves.ts) unless a test brings its own. */
  move?: (move: QwenMove) => MovePlan
}

/** `cancelled`: stop it at its next step (`reason` is what the version records: null for the user's own stop). */
type Item = { sessionId: string; versionId: string; cancelled: boolean; reason?: string | null }

/** A workspace's queue: state only (it lives in a process singleton), the code is rebuilt from the deps on every use. */
export type DetailQueue = {
  id: string
  store: DetailStore
  policies: AppPolicies
  waiting: Item[]
  running: Map<string, Item>
  /** Called whenever something finished or stopped, to settle `idle` waits. */
  watchers: Set<() => void>
}

type Picture = { name: string; bytes: Uint8Array }
/** A run ready to go: its workflow and parameters, and the pictures it is sent (`workingSource`: no bigger than it works with). */
type Prepared = {
  workflow: string
  parameters: PlannedRun['parameters']
  image: Picture
  /** the references used, as image 2, 3… */
  references: Picture[]
  control: Picture | null
  /** stages of models/comfyui.json to fetch first (a move's LoRA) */
  stages: string[]
}

function describe(error: unknown, policies: AppPolicies): string {
  const text = error instanceof Error ? error.message : 'The run failed.'
  return text.slice(0, policies.validation.errorChars)
}

export function createDetailJobs(deps: DetailJobDeps, queues: Map<string, DetailQueue> = new Map(), registry: ImageRunRegistry = new Map()) {
  const planMoveOf = deps.move ?? planMove
  const fetchStage = deps.stage ?? ((label, stage, signal, report) => ensureSupportStage(label, stage, signal, report))

  /** Runner deps for one workspace: its captured id and policies, whenever the run executes. `stages` are fetched first (a move's LoRA). */
  const runsOf = (queue: DetailQueue, stages: readonly string[] = []) => createImageRuns({
    ...deps, workspaceId: () => queue.id, policies: async () => queue.policies,
    prepare: async (input, signal, report) => {
      for (const stage of stages) {
        report({ stage: 'Fetching models', progress: null })
        const label = stage === MING_LAYER_STAGE ? 'Ming-Image 0.2 Layer' : 'Qwen-Image move'
        await fetchStage(label, stage, signal, (value) => report({ stage: 'Fetching models', progress: value.progress && value.progress.max > 0 ? { value: value.progress.value, max: value.progress.max } : null }))
      }
      if (input.workflow === MING_LAYER_WORKFLOW || input.workflow === KANDINSKY_IMAGESR_WORKFLOW) {
        if (input.workflow === KANDINSKY_IMAGESR_WORKFLOW) {
          await ensureSupportStage('Kandinsky ImageSR 2.0', KANDINSKY_IMAGESR_STAGE, signal, report)
        }
        return {}
      }
      if (input.workflow === ENHANCE_WORKFLOW) {
        await (deps.upscaler ?? ((s, r) => ensureSupportStage('Image enhancement', UPSCALER_STAGE, s, r)))(signal, report)
        // without the redraw nothing but the upscaler is loaded
        if (input.parameters.refine === false) return {}
      }
      return await deps.prepare?.(input, signal, report)
    },
  }, registry)

  /** The queue of the workspace this request works in, bound to its store and policies from now on. */
  async function queueOf(): Promise<DetailQueue> {
    const policies = await deps.policies()
    const [store, id] = await Promise.all([deps.store.capture(policies), Promise.resolve(deps.workspaceId())])
    let queue = queues.get(id)
    if (!queue) queues.set(id, queue = { id, store, policies, waiting: [], running: new Map(), watchers: new Set() })
    queue.store = store
    queue.policies = policies
    return queue
  }

  const settle = (queue: DetailQueue) => { for (const watcher of [...queue.watchers]) watcher() }
  const inSession = (sessionId: string) => (item: Item) => item.sessionId === sessionId

  /** What a request needs of the session before it is queued: the references it uses (`{{name}}` tags, a move's pictures) and its label. Throws a sentence. */
  function resolve(session: DetailSession, request: DetailRequest): { used: DetailReference[]; label: string | null } {
    if (request.operation === 'edit') {
      if (request.keepIdentity && request.size) throw new Error('Keep identity keeps the picture\'s own shape, so it cannot take a new size: leave one of them out.')
      return { used: slotsFor(request.instruction, session.references).used, label: null }
    }
    if (request.operation !== 'move') return { used: [], label: null }
    const moved = planMoveOf(request.move)
    const used = moved.references.map((name) => referenceNamed(session.references, name))
    if (moved.control) referenceNamed(session.references, moved.control.from)
    if (used.length > DETAIL_MAX_REFERENCES) throw new Error(`This move uses ${used.length} references; a run uses at most ${DETAIL_MAX_REFERENCES}.`)
    return { used, label: moved.label }
  }

  /** Everything a version's run needs, or why it cannot run (a plain sentence). */
  async function plan(queue: DetailQueue, session: DetailSession, version: DetailVersion): Promise<Prepared> {
    const { store, policies } = queue
    const request = version.request
    if (!request) throw new Error('This version has nothing to run.')
    const source = findVersion(session, version.parentId)
    if (!source?.image || source.status !== 'complete') throw new Error('The picture this version starts from is no longer in the session.')
    const image = await store.readImage(session.id, source.id)
    if (!image) throw new Error('The picture this version starts from is no longer in the session.')
    const size = { width: source.image.width, height: source.image.height }
    const seed = ('seed' in request ? request.seed : null) ?? deps.seed()
    // `cover`: the size the run works at; the pictures it is sent are scaled down to it when larger
    const done = async (run: PlannedRun, cover: { width: number; height: number }, extra: { image?: Uint8Array; references?: Uint8Array[]; control?: Uint8Array | null; stages?: string[] } = {}): Promise<Prepared> => ({
      workflow: run.workflow, parameters: run.parameters,
      image: await workingSource(extra.image ?? image, cover, source.id),
      references: await Promise.all((extra.references ?? []).map((bytes, index) => workingSource(bytes, cover, `${version.id}-reference-${index + 1}`))),
      control: extra.control ? await workingSource(extra.control, cover, `${version.id}-control`) : null,
      stages: extra.stages ?? [],
    })

    if (request.operation === 'resize') {
      const box = targetBox(parseTarget(request.size, size), size, request.fit, { min: 8, max: policies.edit.enhance.maxEdge, multiple: 8 })
      return await done(planResize(box), box)
    }
    if (request.operation === 'decompose') {
      const prompt = request.prompt?.trim() ?? ''
      return await done({ workflow: MING_LAYER_WORKFLOW, prompt, parameters: { layers: request.layers, prompt, seed } }, size, { stages: [MING_LAYER_STAGE] })
    }
    if (request.operation === 'enhance' && request.upscaler === 'kandinsky') {
      const box = targetBox(parseTarget(request.size, size), size, 'contain', { min: 64, max: policies.edit.enhance.maxEdge, multiple: 32 })
      const run = planKandinskyEnhance({ ...box, strength: request.strength, sourceWidth: size.width, sourceHeight: size.height })
      return await done(run, size)
    }
    const inference = await deps.inference(store, session.id)
    if (request.operation === 'enhance') {
      const box = targetBox(parseTarget(request.size, size), size, 'contain', { min: 64, max: policies.edit.enhance.maxEdge, multiple: 32 })
      const upscaler = request.upscaler === 'art' ? UPSCALER_FILES.art : UPSCALER_FILES.photo
      const run = planEnhance(inference, { ...box, strength: request.strength, prompt: request.prompt, steps: policies.edit.enhance.steps, seed, refineMegapixels: policies.edit.enhance.refineMegapixels, upscaler })
      // the redraw runs the session's model: refused when the setup cannot run it
      if (run.parameters.refine) {
        const problem = inferenceProblem(inference)
        if (problem) throw new Error(problem.reason)
      }
      return await done(run, { width: Number(run.parameters.refine_width), height: Number(run.parameters.refine_height) })
    }
    // edits and moves are Qwen-Image instruction edits
    const problem = inferenceProblem(inference, true)
    if (problem) throw new Error(problem.reason)
    const recorded = recordedReferences(version.used, session.references)
    const readReference = async (reference: DetailReference) => {
      const bytes = await store.readReferenceImage(session.id, reference.id)
      if (!bytes) throw new Error(`The picture of the reference ${reference.name} is missing.`)
      return bytes
    }
    let instruction: string
    let used: DetailReference[]
    let moved: MovePlan | null = null
    if (request.operation === 'edit') {
      ({ instruction, used } = slotsFor(request.instruction, recorded))
    } else {
      moved = planMoveOf(request.move)
      instruction = moved.instruction
      used = moved.references.map((name) => referenceNamed(recorded, name))
    }
    if (used.length && !editsTakeReferences(inference)) throw new Error(`${inference.edit.definition.label} edits cannot take reference pictures.`)
    if (used.length > DETAIL_MAX_REFERENCES) throw new Error(`A run uses at most ${DETAIL_MAX_REFERENCES} references.`)
    const keepFrame = request.operation === 'edit' && request.keepIdentity === true
    if (keepFrame && request.operation === 'edit' && request.size) throw new Error('Keep identity keeps the picture\'s own shape, so it cannot take a new size: leave one of them out.')
    // a move's control makes the edit follow the pose, depth or lines of a reference
    const followed = moved?.control ? referenceNamed(session.references, moved.control.from) : null
    const control: ImageControl | undefined = moved?.control ? {
      type: moved.control.type, source: { kind: 'image', preprocess: true },
      strength: moved.control.strength ?? CONTROL_DEFAULTS.strength, start: CONTROL_DEFAULTS.start, end: CONTROL_DEFAULTS.end,
    } : undefined
    const controlBytes = followed ? await readReference(followed) : null
    // a restage draws a new picture laid out like the reference: the reference is image 1 (the layout guide) and the frame is the main picture's shape
    const restage = request.operation === 'move' && request.move.move === 'restage' && followed
    const start = restage ? controlBytes! : image
    const startSize = restage ? pngSize(start) : size
    let output: EditOutput
    if (restage) output = { ...editOutput(inference.edit, startSize, { size: `${size.width}x${size.height}`, fit: 'reframe' }, policies.images.dimensions), fit: 'reframe' as const, place: undefined }
    else if (moved?.size) {
      output = editOutput(inference.edit, size, { size: moved.size.value, fit: moved.size.fit }, policies.images.dimensions)
      if (output.fit !== 'extend') throw new Error(`${describeSize(output.width, output.height)} has the picture's own shape, so there is no new space to fill; ask for another shape.`)
    } else {
      output = editOutput(inference.edit, size, { size: request.operation === 'edit' && request.size ? editSizeText(request.size, size) : undefined }, policies.images.dimensions)
    }
    const run = planEdit(inference, { mode: 'instruction', instruction, keepFrame, seed, size: startSize, output, control })
    // a move's LoRAs come after the session's own
    if (moved?.loras.length) run.parameters.loras = [...Array.isArray(run.parameters.loras) ? run.parameters.loras : [], ...moved.loras]
    return await done(run, output.place ?? output, {
      image: start, references: await Promise.all(used.map(readReference)), control: controlBytes, stages: moved?.stages ?? [],
    })
  }

  /** Runs one queued version to its end. Never throws: whatever goes wrong is that version's failure. */
  async function run(queue: DetailQueue, item: Item): Promise<void> {
    const { sessionId, versionId } = item
    const { store } = queue
    const fail = (status: 'failed' | 'cancelled', error: string | null) => store.failVersion(sessionId, versionId, status, error).then(() => {}, () => {})
    let prepared: Prepared
    let queuedVersion: DetailVersion | undefined
    try {
      const session = await store.session(sessionId)
      const version = session?.versions.find((candidate) => candidate.id === versionId)
      // thrown out, cancelled or run meanwhile: nothing left to do
      if (!session || !version || version.status !== 'queued') return
      queuedVersion = version
      if (item.cancelled) return await fail('cancelled', item.reason ?? null)
      prepared = await plan(queue, session, version)
      if (item.cancelled) return await fail('cancelled', item.reason ?? null)
      await store.startVersion(sessionId, versionId, { workflow: prepared.workflow, parameters: withoutRecipeNotes({ ...prepared.parameters }) })
      if (item.cancelled) return await fail('cancelled', item.reason ?? null)
    } catch (error) {
      return await fail('failed', describe(error, queue.policies))
    }
    try {
      const decompose = prepared.workflow === MING_LAYER_WORKFLOW
      const started = await runsOf(queue, prepared.stages).start({
        ownerId: versionId, outputId: versionId, kind: 'edit', models: runModels(prepared.parameters),
        input: async () => {
          // the recipe's basis is a run note, not a workflow parameter: kept with the version, never submitted
          const parameters: Record<string, WorkflowValue> = withoutControlNotes(withoutRecipeNotes({ ...prepared.parameters }))
          parameters.image = prepared.image
          prepared.references.forEach((reference, index) => { parameters[REFERENCE_INPUTS[index]!] = reference })
          if (prepared.control) parameters.control_image = prepared.control
          return { workflow: prepared.workflow, parameters }
        },
        ...(decompose
          ? {
            output: { name: 'images', as: 'images' as const, many: true },
            collect: async (outputs, recorded) => {
              const images = outputs.map((entry) => entry.bytes).filter((bytes): bytes is Uint8Array => bytes instanceof Uint8Array && bytes.length > 0)
              if (images.length === 0) throw new Error('Ming-Image 0.2 Layer returned no layer images.')
              const saved = [await store.completeVersionSaved(sessionId, versionId, images[0]!, recorded)]
              const parentId = queuedVersion?.parentId
              const request = queuedVersion?.request
              if (images.length > 1 && parentId && request) {
                const extraWork = images.slice(1).map((_, idx) => ({
                  id: uuidv7(), from: parentId, request, label: `Layer ${idx + 2}`, used: [],
                  batch: queuedVersion?.batch ?? versionId, by: queuedVersion?.by ?? 'user' as const,
                }))
                await store.addVersions(sessionId, extraWork)
                for (let idx = 0; idx < extraWork.length; idx++) {
                  const extra = extraWork[idx]!
                  await store.startVersion(sessionId, extra.id, { workflow: prepared.workflow, parameters: recorded })
                  saved.push(await store.completeVersionSaved(sessionId, extra.id, images[idx + 1]!, recorded))
                }
              }
              return saved
            },
          }
          : {
            complete: (png, recorded) => store.completeVersionSaved(sessionId, versionId, png, { ...recorded, ...recipeNotes(prepared.parameters), ...controlNotes(prepared.parameters) }),
          }),
        fail: async (status, error) => { await store.failVersion(sessionId, versionId, status === 'error' ? 'failed' : 'cancelled', error) },
      })
      // stopped while the run was being started: it is live now, so it is cancelled like any other
      if (item.cancelled) await runsOf(queue).cancel(versionId)
      await started.finished
    } catch (error) {
      // refused before it started (the NSFW setting hides a model): the version records why
      await fail('failed', describe(error, queue.policies))
    }
  }

  /** Starts waiting versions, oldest first, up to the workspace's concurrency. */
  function pump(queue: DetailQueue): void {
    while (queue.running.size < queue.policies.edit.concurrency && queue.waiting.length) {
      const item = queue.waiting.shift()!
      queue.running.set(item.versionId, item)
      void run(queue, item).finally(() => {
        queue.running.delete(item.versionId)
        pump(queue)
        settle(queue)
      })
    }
  }

  const wait = (queue: DetailQueue, item: Omit<Item, 'cancelled'>) => {
    if (queue.running.has(item.versionId) || queue.waiting.some((other) => other.versionId === item.versionId)) return
    queue.waiting.push({ ...item, cancelled: false })
  }

  async function stateOf(queue: DetailQueue, sessionId: string): Promise<DetailQueueState> {
    const runs = runsOf(queue)
    const session = await queue.store.session(sessionId)
    return {
      queued: queue.waiting.filter(inSession(sessionId)).length,
      running: [...queue.running.values()].filter(inSession(sessionId)).map((item) => ({ versionId: item.versionId, job: runs.get(item.versionId) })),
      failed: session?.versions.filter((version) => version.status === 'failed').length ?? 0,
    }
  }

  /** Stops queued and running work (all of a session's, or the given versions); returns how many stopped. */
  async function cancelWork(queue: DetailQueue, sessionId: string, versionIds?: readonly string[]): Promise<number> {
    const only = versionIds && new Set(versionIds)
    const matches = (item: Item) => item.sessionId === sessionId && (!only || only.has(item.versionId))
    const queued = queue.waiting.filter(matches)
    queue.waiting = queue.waiting.filter((item) => !matches(item))
    await Promise.all(queued.map((item) => queue.store.failVersion(sessionId, item.versionId, 'cancelled', null).catch(() => {})))
    const running = [...queue.running.values()].filter(matches)
    const runs = runsOf(queue)
    // one still planning is stopped at its next step; one with a live run is cancelled in ComfyUI
    await Promise.all(running.map(async (item) => { item.cancelled = true; await runs.cancel(item.versionId) }))
    settle(queue)
    return queued.length + running.length
  }

  return {
    async enqueue(sessionId: string, input: DetailEnqueue): Promise<{ versionIds: string[] }> {
      const queue = await queueOf()
      const { store, policies } = queue
      if (!UUID.test(sessionId)) throw new Error('This session no longer exists.')
      const session = await store.session(sessionId)
      if (!session) throw new Error('This session no longer exists.')
      const count = input.count ?? 1
      if (!Number.isInteger(count) || count < 1) throw new Error('A count is a whole number from 1.')
      if (count > policies.edit.batchMax) throw new Error(`One request queues at most ${policies.edit.batchMax} versions; this one has ${count}. Split it into smaller requests.`)
      if (count > 1 && input.request.operation !== 'edit' && input.request.operation !== 'move') throw new Error('Only an edit or a move makes several variations; a resize or an enhancement makes one version.')
      const fromId = input.from ?? session.main
      if (!fromId) throw new Error('This session has no main picture yet: drop or send one in first.')
      const from = findVersion(session, fromId)
      if (!from) throw new Error(`This session has no version ${fromId}.`)
      if (from.status !== 'complete') throw new Error(`The version to start from is not finished (${from.status}).`)
      // an unknown {{name}}, more references than a run takes, a move that is not one: refused here, in a sentence, before anything is queued
      const { used, label } = resolve(session, input.request)
      const batch = count > 1 ? uuidv7() : null
      const first = 'seed' in input.request ? input.request.seed : null
      const work = Array.from({ length: count }, (_, index) => ({
        id: uuidv7(), from: fromId, label: input.label?.trim() || label || '', used: used.map((reference) => ({ id: reference.id, name: reference.name })), batch, by: input.by,
        // given a seed, the variations count up from it; else each draws its own when it runs
        request: (typeof first === 'number' && index > 0 ? { ...input.request, seed: first + index } : input.request) as DetailRequest,
      }))
      const versions = await store.addVersions(sessionId, work)
      versions.forEach((version) => wait(queue, { sessionId, versionId: version.id }))
      pump(queue)
      return { versionIds: versions.map((version) => version.id) }
    },

    async cancel(sessionId: string, versionIds?: readonly string[]): Promise<number> {
      return await cancelWork(await queueOf(), sessionId, versionIds)
    },

    async retry(sessionId: string, versionId: string): Promise<void> {
      const queue = await queueOf()
      await queue.store.requeueVersion(sessionId, versionId)
      wait(queue, { sessionId, versionId })
      pump(queue)
    },

    async resume(sessionId: string): Promise<void> {
      const queue = await queueOf()
      for (const version of await queue.store.pending(sessionId)) {
        if (queue.running.has(version.id) || queue.waiting.some((item) => item.versionId === version.id)) continue
        if (version.status === 'running') {
          // left running by a process that ended: no run is live for it, so it goes back to the queue
          try {
            await queue.store.failVersion(sessionId, version.id, 'cancelled', 'Interrupted by a restart.')
            await queue.store.requeueVersion(sessionId, version.id)
          } catch { continue }
        }
        wait(queue, { sessionId, versionId: version.id })
      }
      pump(queue)
    },

    async state(sessionId: string): Promise<DetailQueueState> {
      return await stateOf(await queueOf(), sessionId)
    },

    async idle(sessionId: string, ms: number, signal?: AbortSignal): Promise<DetailQueueState> {
      const queue = await queueOf()
      const busy = () => queue.waiting.some(inSession(sessionId)) || [...queue.running.values()].some(inSession(sessionId))
      if (busy() && !signal?.aborted) {
        await new Promise<void>((resolve) => {
          const finish = () => {
            clearTimeout(timer)
            signal?.removeEventListener('abort', finish)
            queue.watchers.delete(check)
            resolve()
          }
          const check = () => { if (!busy()) finish() }
          const timer = setTimeout(finish, Math.max(0, ms))
          signal?.addEventListener('abort', finish, { once: true })
          queue.watchers.add(check)
        })
      }
      return await stateOf(queue, sessionId)
    },

    job(versionId: string): ImageJob | null {
      const active = registry.get(versionId)
      return active ? structuredClone(active.job) : null
    },
    list(): readonly ImageJob[] {
      return [...registry.values()].map((active) => structuredClone(active.job))
    },

    /** The workspace closed or locked: runs stop, queued versions stay queued until the session opens again. */
    async cancelAll(reason = 'The workspace closed.', workspaceId?: string): Promise<void> {
      const stopped = [...queues.values()].filter((queue) => workspaceId === undefined || queue.id === workspaceId)
      // waiting versions stay queued in the store for the session to open again; one still planning stops at its next step
      for (const queue of stopped) {
        queue.waiting = []
        for (const item of queue.running.values()) Object.assign(item, { cancelled: true, reason })
      }
      await Promise.all(stopped.map((queue) => runsOf(queue).cancelAll(reason, queue.id)))
      for (const queue of stopped) settle(queue)
    },

    /** The NSFW setting turned off: stop this workspace's runs on now-hidden models. */
    async cancelBlocked(workspaceId: string, blocked: Parameters<ReturnType<typeof createImageRuns>['cancelBlocked']>[1]): Promise<void> {
      const queue = queues.get(workspaceId)
      if (queue) await runsOf(queue).cancelBlocked(workspaceId, blocked)
    },
  } satisfies DetailJobs & { cancelBlocked: unknown }
}

export const detailJobs = createDetailJobs(
  { ...defaultImageRunDeps, store: detailStore, inference: async (store, sessionId) => detailInference(store, sessionId, await agentDocStore.load()) },
  processSingleton('image-detail.queue', () => new Map<string, DetailQueue>()),
  processSingleton('image-detail.imageRuns', () => new Map()),
)

// Runs write into the open workspace: stop them before it changes or locks.
beforeWorkspaceChange((storeId) => detailJobs.cancelAll('The workspace closed.', storeId))

// The workspace turned NSFW off: stop its runs on now-hidden models.
modelPolicyEnforcer.onBlocked('image-detail', (workspaceId, blocked) => detailJobs.cancelBlocked(workspaceId, blocked))
