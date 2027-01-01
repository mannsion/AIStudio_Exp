import type { ImageJob } from '~/lib/image-runs/types'
import { uuidv7 } from '~/lib/ids'
import { inferenceProblem, type ActiveImageInference } from '~/lib/image-inference/config'
import type { ImageControl } from '~/lib/image-inference/control'
import { editOutput, editsTakeReferences, planEdit, planEnhance, planKandinskyEnhance, planResize, type PlannedRun } from '~/lib/image-inference/plan'
import { recipeNotes, withoutRecipeNotes } from '~/lib/image-inference/recipe'
import { KANDINSKY_IMAGESR_STAGE, KANDINSKY_IMAGESR_WORKFLOW, UPSCALER_FILES, UPSCALER_STAGE } from '~/lib/image-inference/refine'
import type { AppPolicies } from '~/lib/policies/schema'
import { agentDocStore } from '~/server/agent-docs/store'
import type { WorkflowValue } from '~/server/comfy/workflows'
import { createImageRuns, defaultImageRunDeps, type ImageRunDeps, type ImageRunRegistry, runModels } from '~/server/image-runs/runner'
import { ensureSupportStage } from '~/server/image-runs/support'
import { modelPolicyEnforcer } from '~/server/models-policy/enforce'
import { processSingleton } from '~/server/process-singleton'
import { beforeWorkspaceChange } from '~/server/workspaces/session'
import type { EditQueueState, EditStack, EditVersion, EditWork } from '../contracts/types'
import { describeSize, editSizeText, parseTarget, targetBox } from '../domain/sizes'
import { boardInference } from './board-setup'
import type { EditJobs, EditStore } from './context'
import { editStore } from './edit-store'
import { workingSource } from './working-source'

/**
 * The work queue of Image Edit. Every queued version is one ComfyUI run (ownerId and outputId are the version's id), and a
 * workspace runs a few at a time (policy `edit.concurrency`), oldest first, after the request that queued them has
 * returned: the store, the policies and the workspace id of that request are captured with the queue, so a hundred
 * enhancements keep running when the agent's turn is over. A version is recorded as queued before it waits and as running
 * when it starts; a planning error fails that version only, never the queue. Nothing here overwrites a picture: a run's
 * result is saved as the version it belongs to (store.completeVersion applies its `then`).
 */

/** The workflow that needs the 4x upscaler model before it can run. */
const ENHANCE_WORKFLOW = 'qwen-image-enhance'
// The upscaler stage and the model files of the request's `upscaler` choice (the workflow's own default is the photo one) are
// shared with the second pass of SDXL generations (src/lib/image-inference/refine.ts).
export { UPSCALER_FILES, UPSCALER_STAGE }
const IMPROVED_EDIT = 'An improved version cannot be edited: edit the picture it improves.'
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

export type EditJobDeps = ImageRunDeps & {
  /** The store of the request the queue is started from; the queue captures it. */
  store: EditStore
  /** The engine a board's edits, fills and enhancements run on. */
  inference: (store: EditStore, boardId: string) => Promise<ActiveImageInference>
  /** Waits for the upscaler to be in Weightroom (downloading it, with progress); the default fetches the models stage. */
  upscaler?: (signal: AbortSignal, report: Parameters<NonNullable<ImageRunDeps['prepare']>>[2]) => Promise<void>
}

/** `cancelled`: stop it at its next step (`reason` is what the version records: null for the user's own stop). */
type Item = { boardId: string; stackId: string; versionId: string; cancelled: boolean; reason?: string | null }

/** A workspace's queue: state only (it lives in a process singleton), the code is rebuilt from the deps on every use. */
export type EditQueue = {
  id: string
  store: EditStore
  policies: AppPolicies
  waiting: Item[]
  running: Map<string, Item>
  /** Called whenever something finished or stopped, to settle `idle` waits. */
  watchers: Set<() => void>
}

/** A run ready to go: its workflow and parameters, and the pictures it is sent (`workingSource`: no bigger than it works with). */
type Prepared = { workflow: string; parameters: Record<string, string | number | boolean | { name: string; strength: number }[]>; image: { name: string; bytes: Uint8Array }; reference: { name: string; bytes: Uint8Array } | null; control: { name: string; bytes: Uint8Array } | null }

function describe(error: unknown, policies: AppPolicies): string {
  const text = error instanceof Error ? error.message : 'The run failed.'
  return text.slice(0, policies.validation.errorChars)
}

export function createEditJobs(deps: EditJobDeps, queues: Map<string, EditQueue> = new Map(), registry: ImageRunRegistry = new Map()) {
  /** Enhance runs fetch the upscaler first, then (with a redraw) the engine's own files like every other run. */
  const prepare: NonNullable<ImageRunDeps['prepare']> = async (input, signal, report) => {
    if (input.workflow === KANDINSKY_IMAGESR_WORKFLOW) {
      await ensureSupportStage('Kandinsky ImageSR 2.0', KANDINSKY_IMAGESR_STAGE, signal, report)
      return {}
    }
    if (input.workflow === ENHANCE_WORKFLOW) {
      await (deps.upscaler ?? ((s, r) => ensureSupportStage('Image enhancement', UPSCALER_STAGE, s, r)))(signal, report)
      // without the redraw nothing but the upscaler is loaded
      if (input.parameters.refine === false) return {}
    }
    return await deps.prepare?.(input, signal, report)
  }
  /** Runner deps for one workspace: its captured id and policies, whenever the run executes. */
  const runsOf = (queue: EditQueue) => createImageRuns({ ...deps, workspaceId: () => queue.id, policies: async () => queue.policies, prepare }, registry)

  /** The queue of the workspace this request works in, bound to its store and policies from now on. */
  async function queueOf(): Promise<EditQueue> {
    const policies = await deps.policies()
    const [store, id] = await Promise.all([deps.store.capture(policies), Promise.resolve(deps.workspaceId())])
    let queue = queues.get(id)
    if (!queue) queues.set(id, queue = { id, store, policies, waiting: [], running: new Map(), watchers: new Set() })
    queue.store = store
    queue.policies = policies
    return queue
  }

  const settle = (queue: EditQueue) => { for (const watcher of [...queue.watchers]) watcher() }
  const onBoard = (boardId: string) => (item: Item) => item.boardId === boardId

  /** Everything a version's run needs, or why it cannot run (a plain sentence). */
  async function plan(queue: EditQueue, boardId: string, stack: EditStack, version: EditVersion): Promise<Prepared> {
    const { store, policies } = queue
    const request = version.request
    if (!request) throw new Error('This version has nothing to run.')
    const source = stack.versions.find((candidate) => candidate.id === version.parentId)
    if (!source?.image) throw new Error('The picture this version starts from is no longer in the stack.')
    const image = await store.readImage(boardId, stack.id, source.id)
    if (!image) throw new Error('The picture this version starts from is no longer in the stack.')
    const size = { width: source.image.width, height: source.image.height }
    const seed = ('seed' in request ? request.seed : null) ?? deps.seed()
    // `cover`: the size the run works at; the pictures it is sent are scaled down to it when larger
    const done = async (run: PlannedRun, cover: { width: number; height: number }, reference: Uint8Array | null = null, control: Uint8Array | null = null): Promise<Prepared> => ({
      workflow: run.workflow, parameters: run.parameters,
      image: await workingSource(image, cover, source.id),
      reference: reference ? await workingSource(reference, cover, `${version.id}-reference`) : null,
      control: control ? await workingSource(control, cover, `${version.id}-control`) : null,
    })

    if (request.operation === 'resize') {
      const box = targetBox(parseTarget(request.size, size), size, request.fit, { min: 8, max: policies.edit.enhance.maxEdge, multiple: 8 })
      return await done(planResize(box), box)
    }
    if (request.operation === 'enhance' && request.upscaler === 'kandinsky') {
      const box = targetBox(parseTarget(request.size, size), size, request.fit, { min: 64, max: policies.edit.enhance.maxEdge, multiple: 32 })
      const run = planKandinskyEnhance({ ...box, strength: request.strength, sourceWidth: size.width, sourceHeight: size.height })
      return await done(run, size)
    }
    const inference = await deps.inference(store, boardId)
    if (request.operation === 'enhance') {
      const box = targetBox(parseTarget(request.size, size), size, request.fit, { min: 64, max: policies.edit.enhance.maxEdge, multiple: 32 })
      const upscaler = request.upscaler === 'art' ? UPSCALER_FILES.art : UPSCALER_FILES.photo
      const run = planEnhance(inference, { ...box, strength: request.strength, prompt: request.prompt, steps: policies.edit.enhance.steps, seed, refineMegapixels: policies.edit.enhance.refineMegapixels, upscaler })
      // the redraw runs the board's model: refused when the setup cannot run it
      if (run.parameters.refine) {
        const problem = inferenceProblem(inference)
        if (problem) throw new Error(problem.reason)
      }
      // the upscaler starts from a picture no larger than the size it is scaled to before the redraw
      return await done(run, { width: Number(run.parameters.refine_width), height: Number(run.parameters.refine_height) })
    }
    // edits and fills are Qwen-Image instruction edits
    const problem = inferenceProblem(inference, true)
    if (problem) throw new Error(problem.reason)
    let reference: Uint8Array | null = null
    if (request.operation === 'edit' && request.reference) {
      if (!editsTakeReferences(inference)) throw new Error(`${inference.edit.definition.label} edits cannot take a reference picture.`)
      if (request.reference.versionId === source.id) throw new Error('The reference is the picture being edited; use another picture as the reference.')
      const other = request.reference.stackId === stack.id ? stack : await store.stack(boardId, request.reference.stackId)
      const found = other?.versions.find((candidate) => candidate.id === request.reference!.versionId)
      if (found?.status !== 'complete') throw new Error('The reference is not a finished picture of this board.')
      reference = await store.readImage(boardId, request.reference.stackId, request.reference.versionId)
      if (!reference) throw new Error('The reference picture is no longer on this board.')
    }
    // ControlNet: a picture source is the control request's version (default: the picture being edited)
    const controlRequest = request.operation === 'edit' ? request.control : undefined
    const controlPicture = controlRequest?.picture
    const control: ImageControl | undefined = controlRequest && { type: controlRequest.type, source: controlRequest.source, strength: controlRequest.strength, start: controlRequest.start, end: controlRequest.end }
    let controlBytes: Uint8Array | null = null
    if (control?.source.kind === 'image') {
      const target = controlPicture ?? { stackId: stack.id, versionId: source.id }
      if (target.versionId === source.id) controlBytes = image
      else {
        const other = target.stackId === stack.id ? stack : await store.stack(boardId, target.stackId)
        if (other?.versions.find((candidate) => candidate.id === target.versionId)?.status !== 'complete') throw new Error('The control picture is not a finished picture of this board.')
        controlBytes = await store.readImage(boardId, target.stackId, target.versionId)
        if (!controlBytes) throw new Error('The control picture is no longer on this board.')
      }
    }
    // a fill always extends; an edit takes the fit it was asked for (scales and long sides become boxes for the planner)
    const output = editOutput(inference.edit, size, { size: request.size ? editSizeText(request.size, size) : undefined, fit: request.operation === 'edit' ? request.fit : 'extend' }, policies.images.dimensions)
    if (request.operation === 'fill' && output.fit !== 'extend') {
      throw new Error(`${describeSize(output.width, output.height)} has the picture's own shape, so there is no new space to fill; ask for another shape.`)
    }
    return await done(planEdit(inference, { mode: 'instruction', instruction: request.instruction, keepFrame: false, seed, size, output, control }), output.place ?? output, reference, controlBytes)
  }

  /** Runs one queued version to its end. Never throws: whatever goes wrong is that version's failure. */
  async function run(queue: EditQueue, item: Item): Promise<void> {
    const { boardId, stackId, versionId } = item
    const { store } = queue
    const fail = (status: 'failed' | 'cancelled', error: string | null) => store.failVersion(boardId, stackId, versionId, status, error).then(() => {}, () => {})
    let prepared: Prepared
    try {
      const stack = await store.stack(boardId, stackId)
      const version = stack?.versions.find((candidate) => candidate.id === versionId)
      // thrown out, cancelled or run meanwhile: nothing left to do
      if (!stack || !version || version.status !== 'queued') return
      if (item.cancelled) return await fail('cancelled', item.reason ?? null)
      prepared = await plan(queue, boardId, stack, version)
      if (item.cancelled) return await fail('cancelled', item.reason ?? null)
      await store.startVersion(boardId, stackId, versionId, { workflow: prepared.workflow, parameters: withoutRecipeNotes({ ...prepared.parameters }) })
      if (item.cancelled) return await fail('cancelled', item.reason ?? null)
    } catch (error) {
      return await fail('failed', describe(error, queue.policies))
    }
    try {
      const started = await runsOf(queue).start({
        ownerId: versionId, outputId: versionId, kind: 'edit', models: runModels(prepared.parameters),
        input: async () => {
          // the recipe's basis is a run note, not a workflow parameter: kept with the version, never submitted
          const parameters: Record<string, WorkflowValue> = withoutRecipeNotes({ ...prepared.parameters })
          parameters.image = prepared.image
          if (prepared.reference) parameters.reference = prepared.reference
          if (prepared.control) parameters.control_image = prepared.control
          return { workflow: prepared.workflow, parameters }
        },
        complete: (png, recorded) => store.completeVersionSaved(boardId, stackId, versionId, png, { ...recorded, ...recipeNotes(prepared.parameters) }),
        fail: async (status, error) => { await store.failVersion(boardId, stackId, versionId, status === 'error' ? 'failed' : 'cancelled', error) },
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
  function pump(queue: EditQueue): void {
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

  const wait = (queue: EditQueue, item: Omit<Item, 'cancelled'>) => {
    if (queue.running.has(item.versionId) || queue.waiting.some((other) => other.versionId === item.versionId)) return
    queue.waiting.push({ ...item, cancelled: false })
  }

  async function stateOf(queue: EditQueue, boardId: string): Promise<EditQueueState> {
    const runs = runsOf(queue)
    const stacks = await queue.store.stacks(boardId)
    return {
      queued: queue.waiting.filter(onBoard(boardId)).length,
      running: [...queue.running.values()].filter(onBoard(boardId)).map((item) => ({ stackId: item.stackId, versionId: item.versionId, job: runs.get(item.versionId) })),
      failed: stacks.reduce((sum, stack) => sum + stack.failed, 0),
    }
  }

  /** Stops queued and running work (all of a board's, one stack's, or one version); returns how many stopped. */
  async function cancelWork(queue: EditQueue, boardId: string, target?: { stackId: string; versionId?: string }): Promise<number> {
    const matches = (item: Item) => item.boardId === boardId && (!target || (item.stackId === target.stackId && (!target.versionId || item.versionId === target.versionId)))
    const queued = queue.waiting.filter(matches)
    queue.waiting = queue.waiting.filter((item) => !matches(item))
    await Promise.all(queued.map((item) => queue.store.failVersion(boardId, item.stackId, item.versionId, 'cancelled', null).catch(() => {})))
    const running = [...queue.running.values()].filter(matches)
    const runs = runsOf(queue)
    // one still planning is stopped at its next step; one with a live run is cancelled in ComfyUI
    await Promise.all(running.map(async (item) => { item.cancelled = true; await runs.cancel(item.versionId) }))
    settle(queue)
    return queued.length + running.length
  }

  return {
    async enqueue(boardId: string, work: readonly EditWork[]): Promise<{ stackId: string; versionId: string }[]> {
      const queue = await queueOf()
      const { store, policies } = queue
      if (!work.length) throw new Error('There is nothing to queue.')
      if (work.length > policies.edit.batchMax) throw new Error(`One request queues at most ${policies.edit.batchMax} versions; this one has ${work.length}. Split it into smaller requests.`)
      if (!(await store.board(boardId))) throw new Error('This edit board no longer exists.')
      const stacks = new Map<string, EditStack>()
      const stackOf = async (stackId: string) => {
        if (!stacks.has(stackId)) {
          const stack = UUID.test(stackId) ? await store.stack(boardId, stackId) : null
          if (!stack) throw new Error(`There is no stack ${stackId} on this board.`)
          stacks.set(stackId, stack)
        }
        return stacks.get(stackId)!
      }
      for (const item of work) {
        const stack = await stackOf(item.stackId)
        const from = stack.versions.find((version) => version.id === item.from)
        if (!from) throw new Error(`"${stack.name}" has no version ${item.from}.`)
        if (from.improved) throw new Error(IMPROVED_EDIT)
        if (from.status !== 'complete') throw new Error(`The version of "${stack.name}" to start from is not finished (${from.status}).`)
        if (item.request.operation === 'enhance' && item.then === 'pick') throw new Error('An improved version is an output, not a version to work from: use "none", "original" or "replace" for an enhancement.')
        const reference = item.request.operation === 'edit' ? item.request.reference : null
        if (reference) {
          const other = reference.stackId === stack.id ? stack : await stackOf(reference.stackId)
          if (other.versions.find((version) => version.id === reference.versionId)?.improved) throw new Error(IMPROVED_EDIT)
          if (other.versions.find((version) => version.id === reference.versionId)?.status !== 'complete') throw new Error(`The reference picture of "${stack.name}" is not a finished version.`)
        }
      }
      // any work but an improving enhancement changes the picture: its improved versions in the queue are cancelled here (the store removes them with the finished ones)
      for (const item of work) {
        if (item.request.operation === 'enhance' && (item.then ?? 'none') === 'none') continue
        for (const version of stacks.get(item.stackId)!.versions) {
          if (version.improved && (version.status === 'queued' || version.status === 'running')) await cancelWork(queue, boardId, { stackId: item.stackId, versionId: version.id })
        }
      }
      const batch = uuidv7()
      const versions = await store.addVersions(boardId, work.map((item) => ({ ...item, batch: item.batch ?? batch, id: uuidv7() })))
      versions.forEach((version, index) => wait(queue, { boardId, stackId: work[index].stackId, versionId: version.id }))
      pump(queue)
      return versions.map((version, index) => ({ stackId: work[index].stackId, versionId: version.id }))
    },

    async cancel(boardId: string, target?: { stackId: string; versionId?: string }): Promise<number> {
      return await cancelWork(await queueOf(), boardId, target)
    },

    async retry(boardId: string, stackId: string, versionId: string): Promise<void> {
      const queue = await queueOf()
      await queue.store.requeueVersion(boardId, stackId, versionId)
      wait(queue, { boardId, stackId, versionId })
      pump(queue)
    },

    async resume(boardId: string): Promise<void> {
      const queue = await queueOf()
      for (const { stackId, version } of await queue.store.pending(boardId)) {
        if (queue.running.has(version.id) || queue.waiting.some((item) => item.versionId === version.id)) continue
        if (version.status === 'running') {
          // left running by a process that ended: no run is live for it, so it goes back to the queue
          try {
            await queue.store.failVersion(boardId, stackId, version.id, 'cancelled', 'Interrupted by a restart.')
            await queue.store.requeueVersion(boardId, stackId, version.id)
          } catch { continue }
        }
        wait(queue, { boardId, stackId, versionId: version.id })
      }
      pump(queue)
    },

    async state(boardId: string): Promise<EditQueueState> {
      return await stateOf(await queueOf(), boardId)
    },

    async idle(boardId: string, ms: number, signal?: AbortSignal): Promise<EditQueueState> {
      const queue = await queueOf()
      const busy = () => queue.waiting.some(onBoard(boardId)) || [...queue.running.values()].some(onBoard(boardId))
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
      return await stateOf(queue, boardId)
    },

    job(versionId: string): ImageJob | null {
      const active = registry.get(versionId)
      return active ? structuredClone(active.job) : null
    },
    list(): readonly ImageJob[] {
      return [...registry.values()].map((active) => structuredClone(active.job))
    },

    /** The workspace closed or locked: runs stop, queued versions stay queued until the board opens again. */
    async cancelAll(reason = 'The workspace closed.', workspaceId?: string): Promise<void> {
      const stopped = [...queues.values()].filter((queue) => workspaceId === undefined || queue.id === workspaceId)
      // waiting versions stay queued in the store for the board to open again; one still planning stops at its next step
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
  } satisfies EditJobs & { cancelBlocked: unknown }
}

export const editJobs = createEditJobs(
  { ...defaultImageRunDeps, store: editStore, inference: async (store, boardId) => boardInference(store, boardId, await agentDocStore.load()) },
  processSingleton('image-edit.queue', () => new Map<string, EditQueue>()),
  processSingleton('image-edit.imageRuns', () => new Map()),
)

// Runs write into the open workspace: stop them before it changes or locks.
beforeWorkspaceChange((storeId) => editJobs.cancelAll('The workspace closed.', storeId))

// The workspace turned NSFW off: stop its runs on now-hidden models.
modelPolicyEnforcer.onBlocked('image-edit', (workspaceId, blocked) => editJobs.cancelBlocked(workspaceId, blocked))
