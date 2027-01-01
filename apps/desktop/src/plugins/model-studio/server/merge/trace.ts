import { uuidv7 } from '~/lib/ids'
import type { ImageJob } from '~/lib/image-runs/types'
import type { AppPolicies } from '~/lib/policies/schema'
import { maskBounds } from '~/server/agents/judging'
import type { WorkflowValue } from '~/server/comfy/workflows'
import { createImageRuns, defaultImageRunDeps, runModels, type ImageRunDeps, type ImageRunRegistry } from '~/server/image-runs/runner'
import { isCompletePng, pngSize } from '~/server/image-runs/png'
import { ensureSupportStage } from '~/server/image-runs/support'
import { decodePng } from '~/server/image-runs/thumbnail'
import { modelPolicyEnforcer } from '~/server/models-policy/enforce'
import { processSingleton } from '~/server/process-singleton'
import { weightroom, type WeightroomClient } from '~/server/weightroom/client'
import { beforeWorkspaceChange } from '~/server/workspaces/session'
import type { MergeExperiment, MergeMask, MergeRegionAttribution, MergeRender, MergeTraceHeader, MergeWeights } from '../../contracts/merge'
import { architectureView } from '../../domain/merge/architectures'
import {
  decodeTrace, maskGrid, rankedCells, regionAttribution, traceCells, traceContrast, traceSpec, weightsFromActivation, type ActivationCell, type TraceCells,
} from '../../domain/merge/trace'
import type { MergeBackend, MergeStore } from '../context'
import { anchorSource, compileCandidate } from './jobs'
import { mergeStore } from './store'

/**
 * Activation traces and regions of Merge Exp renders. A trace is the render drawn again from its own recorded parameters
 * (and, for a candidate, its recipe as the `merge` parameter, so the run goes to the merge worker and merges it again if
 * it was dropped) with the tracer node on: the engine's generate workflow with `trace`, `trace_spec` (compiled from the
 * architecture, domain/merge/trace.ts) and `trace_name`. The workflow's `trace` output comes back as a header (.json) and the
 * maps (.bin), which the store keeps per render. A region is a mask on the render's picture: found by SAM 3 from a phrase
 * (the forge's `forge-features` workflow, stage `image-analysis`) or drawn by hand. Both run through the shared image
 * runner like every merge item, one at a time per workspace, after the request that queued them has returned; their state
 * is on the render (`trace`, `masks`) and in `state()` while they run or after they failed.
 */

const FEATURES_WORKFLOW = 'forge-features'
const ANALYSIS_STAGE = 'image-analysis'
/** The most masks a render keeps (SAM or drawn). */
export const MASKS_MAX = 24
/** The largest drawn mask accepted, in bytes. */
const DRAWN_MASK_BYTES = 16_000_000

/** The store functions of traces and masks (merge/store.ts); the rest of the store is the merge store's. */
export type TraceFiles = {
  writeTrace(id: string, render: string, header: MergeTraceHeader, bin: Uint8Array): Promise<unknown>
  readTrace(id: string, render: string): Promise<{ header: MergeTraceHeader; bin: Uint8Array } | null>
  writeMask(id: string, render: string, mask: string, png: Uint8Array): Promise<unknown>
  readMask(id: string, render: string, mask: string): Promise<Uint8Array | null>
  deleteMask(id: string, render: string, mask: string): Promise<unknown>
}
export type TraceStore = MergeStore & TraceFiles

export type TraceJobDeps = ImageRunDeps & {
  store: TraceStore
  weightroom: () => WeightroomClient
  /** Waits for a stage of models/comfyui.json to be in Weightroom (downloading it, with progress); the default fetches it. */
  stage?: typeof ensureSupportStage
}

type Item = {
  kind: 'trace' | 'segment'
  experimentId: string
  renderId: string
  owner: string
  outputId: string
  cancelled: boolean
  reason?: string | null
  /** A segmentation: the mask it makes and the phrase SAM looks for. */
  mask?: { id: string; phrase: string }
}

export type TraceQueue = {
  id: string
  store: TraceStore
  policies: AppPolicies
  waiting: Item[]
  running: Map<string, Item>
  /** Failed segmentations of this process, by owner id (a failed trace is on its render). */
  failed: Map<string, { item: Item; error: string }>
  watchers: Set<() => void>
}

/** What is running or went wrong for an experiment's traces and masks. */
export type MergeTraceState = {
  queued: number
  running: { kind: Item['kind']; renderId: string; mask: string | null; ownerId: string; job: ImageJob | null }[]
  /** Segmentations that failed or found nothing (this process only); a failed trace shows on its render. */
  problems: { renderId: string; phrase: string | null; error: string }[]
}

const describe = (error: unknown, policies: AppPolicies) => (error instanceof Error ? error.message : 'The run failed.').slice(0, policies.validation.errorChars)
const textOf = (bytes: Uint8Array) => new TextDecoder().decode(bytes)

export function createMergeTraces(deps: TraceJobDeps, queues: Map<string, TraceQueue> = new Map(), registry: ImageRunRegistry = new Map()) {
  const runsOf = (queue: TraceQueue, prepare?: ImageRunDeps['prepare']) =>
    createImageRuns({ ...deps, workspaceId: () => queue.id, policies: async () => queue.policies, ...prepare && { prepare } }, registry)

  /** SAM 3 needs its stage before a mask run; a trace run is its engine's generate workflow, which prepares as any render does. */
  const prepareFor = (workflow: string | null): NonNullable<ImageRunDeps['prepare']> => async (input, signal, report) => {
    if (input.workflow === FEATURES_WORKFLOW) {
      await (deps.stage ?? ensureSupportStage)('Regions', ANALYSIS_STAGE, signal, report)
      return {}
    }
    return workflow ? await deps.prepare?.({ workflow, parameters: input.parameters }, signal, report) : {}
  }

  async function queueOf(): Promise<TraceQueue> {
    const policies = await deps.policies()
    const [captured, id] = await Promise.all([deps.store.capture(policies), Promise.resolve(deps.workspaceId())])
    const store = captured as TraceStore
    let queue = queues.get(id)
    if (!queue) queues.set(id, queue = { id, store, policies, waiting: [], running: new Map(), failed: new Map(), watchers: new Set() })
    queue.store = store
    queue.policies = policies
    return queue
  }

  const settle = (queue: TraceQueue) => { for (const watcher of [...queue.watchers]) watcher() }
  const onExperiment = (experimentId: string) => (item: Item) => item.experimentId === experimentId
  const attempt = (prefix: string) => `${prefix}-${uuidv7()}`

  const experimentOf = async (queue: TraceQueue, experimentId: string) => {
    const experiment = await queue.store.experiment(experimentId)
    if (!experiment) throw new Error('This experiment no longer exists.')
    return experiment
  }
  const renderOf = async (queue: TraceQueue, experimentId: string, renderId: string) => {
    const render = (await queue.store.renders(experimentId)).find((entry) => entry.id === renderId)
    if (!render) throw new Error('This render no longer exists.')
    return render
  }

  const setTrace = (queue: TraceQueue, item: Pick<Item, 'experimentId' | 'renderId'>, change: Partial<NonNullable<MergeRender['trace']>> & { status: NonNullable<MergeRender['trace']>['status'] }) =>
    queue.store.updateRender(item.experimentId, item.renderId, (render) => ({
      ...render, trace: { error: null, createdAt: Date.now(), bytes: null, ...render.trace, ...change, ...change.error != null && { error: change.error.slice(0, queue.policies.validation.errorChars) } },
    }))

  // ---- Trace ----------------------------------------------------------------------------------

  /** The render's own run again with the tracer on: its recorded parameters (the engine's workflow), its candidate's recipe as `merge`, the trace spec. */
  async function planTrace(queue: TraceQueue, experiment: MergeExperiment, render: MergeRender) {
    const { policies } = queue
    const stored = render.parameters
    const workflow = typeof stored?.workflow === 'string' ? stored.workflow : null
    if (!stored || !workflow) throw new Error('This render does not record how it was made, so it cannot be drawn again for a trace.')
    if (!experiment.architecture) throw new Error('The experiment has no architecture yet.')
    const declared = new Set(Object.keys((await deps.loadWorkflow(workflow)).parameters))
    for (const name of ['trace', 'trace_spec', 'trace_name']) {
      if (!declared.has(name)) throw new Error(`The ${workflow} workflow cannot record activation traces yet.`)
    }
    const parameters: Record<string, WorkflowValue> = {}
    for (const [name, value] of Object.entries(stored)) {
      if (name === 'workflow' || name === 'merge' || !declared.has(name) || value === null || value === undefined) continue
      parameters[name] = value as WorkflowValue
    }
    if (declared.has('seed')) parameters.seed = render.seed
    if (declared.has('prompt') && parameters.prompt === undefined) parameters.prompt = render.prompt
    if (render.column.kind === 'candidate') {
      const columnId = render.column.id
      const candidate = experiment.candidates.find((entry) => entry.id === columnId)
      if (!candidate) throw new Error('The candidate this render is for is gone.')
      if (candidate.status === 'failed' || candidate.status === 'cancelled') throw new Error(`"${candidate.name}" did not merge${candidate.error ? `: ${candidate.error}` : '.'}`)
      if (!declared.has('merge')) throw new Error(`The ${workflow} workflow cannot run merged models yet.`)
      if (!anchorSource(experiment, candidate.recipe)) throw new Error('The candidate has no model source to render with.')
      parameters.merge = await compileCandidate(deps.weightroom(), experiment, candidate, false)
    }
    const spec = traceSpec(experiment.architecture, { grid: policies.studio.trace.grid, buckets: policies.studio.trace.stepBuckets })
    parameters.trace = true
    parameters.trace_spec = JSON.stringify(spec)
    parameters.trace_name = render.id
    if (declared.has('trace_render')) parameters.trace_render = render.id
    if (declared.has('trace_arch')) parameters.trace_arch = experiment.architecture
    return { workflow, parameters, models: runModels(parameters), architecture: experiment.architecture }
  }

  async function runTrace(queue: TraceQueue, item: Item): Promise<void> {
    const { store } = queue
    const [experiment, render] = await Promise.all([experimentOf(queue, item.experimentId), renderOf(queue, item.experimentId, item.renderId)])
    if (render.trace?.status !== 'queued') return
    if (render.status !== 'complete') throw new Error('Only a finished render can be traced.')
    if (item.cancelled) return void await setTrace(queue, item, { status: 'cancelled', error: item.reason ?? null })
    const planned = await planTrace(queue, experiment, render)
    if (item.cancelled) return void await setTrace(queue, item, { status: 'cancelled', error: item.reason ?? null })
    await setTrace(queue, item, { status: 'running', error: null })
    const runs = runsOf(queue, prepareFor(planned.workflow))
    const started = await runs.start({
      ownerId: item.owner, outputId: item.outputId, kind: 'trace', models: planned.models,
      output: { name: 'trace', as: 'traces' },
      input: async () => ({ workflow: planned.workflow, parameters: { ...planned.parameters } }),
      collect: async (outputs) => {
        const trace = outputs[0]
        if (!trace?.bytes || !trace.companion) throw new Error('The trace came back without its header.')
        const header = JSON.parse(textOf(trace.companion)) as MergeTraceHeader
        if (header.v !== 1 || !Array.isArray(header.modules) || !(header.grid > 0) || !(header.buckets > 0)) throw new Error('The trace header is not one this version reads.')
        // the maps and the header must agree before anything is kept
        decodeTrace(header, trace.bytes)
        await store.writeTrace(item.experimentId, render.id, { ...header, render: render.id, arch: header.arch || planned.architecture }, trace.bytes)
        await setTrace(queue, item, { status: 'complete', error: null, bytes: trace.bytes.byteLength })
      },
      fail: async (status, error) => { await setTrace(queue, item, { status: status === 'error' ? 'failed' : 'cancelled', error: error ?? null }).catch(() => {}) },
    })
    if (item.cancelled) await runs.cancel(item.owner)
    await started.finished
  }

  // ---- Segment --------------------------------------------------------------------------------

  async function runSegment(queue: TraceQueue, item: Item): Promise<void> {
    const { store, policies } = queue
    const mask = item.mask!
    const [render, image] = await Promise.all([renderOf(queue, item.experimentId, item.renderId), store.readImage(item.experimentId, item.renderId)])
    if (!image) throw new Error('The render to segment has no picture.')
    if (item.cancelled) return
    const runs = runsOf(queue, prepareFor(null))
    const started = await runs.start({
      ownerId: item.owner, outputId: item.outputId, kind: 'features',
      input: async () => ({ workflow: FEATURES_WORKFLOW, parameters: { image: { name: 'render.png', bytes: image }, phrase: mask.phrase, threshold: policies.studio.dissect.threshold } }),
      complete: async (png) => {
        const raster = decodePng(png)
        if (raster && !maskBounds(raster)) {
          queue.failed.set(item.owner, { item, error: `SAM found nothing for "${mask.phrase}" in this picture. Try other words.` })
          return
        }
        await store.writeMask(item.experimentId, render.id, mask.id, png)
        const replaced: string[] = []
        await store.updateRender(item.experimentId, render.id, (current) => {
          const same = (entry: MergeMask) => entry.source === 'sam' && entry.phrase.trim().toLowerCase() === mask.phrase.trim().toLowerCase()
          replaced.push(...(current.masks ?? []).filter(same).map((entry) => entry.id))
          return { ...current, masks: [...(current.masks ?? []).filter((entry) => !same(entry)), { id: mask.id, phrase: mask.phrase, source: 'sam', createdAt: Date.now() }] }
        })
        for (const old of replaced) await store.deleteMask(item.experimentId, render.id, old).catch(() => {})
      },
      fail: async (status, error) => { if (status === 'error') queue.failed.set(item.owner, { item, error: error ?? 'The segmentation failed.' }) },
    })
    if (item.cancelled) await runs.cancel(item.owner)
    await started.finished
  }

  /** Runs one queued item to its end. Never throws: whatever goes wrong is that item's failure. */
  async function run(queue: TraceQueue, item: Item): Promise<void> {
    try {
      if (item.kind === 'trace') await runTrace(queue, item)
      else await runSegment(queue, item)
    } catch (error) {
      const text = describe(error, queue.policies)
      if (item.kind === 'trace') await setTrace(queue, item, { status: 'failed', error: text }).catch(() => {})
      else queue.failed.set(item.owner, { item, error: text })
    }
  }

  function pump(queue: TraceQueue): void {
    while (queue.running.size < 1 && queue.waiting.length) {
      const item = queue.waiting.shift()!
      queue.running.set(item.owner, item)
      void run(queue, item).finally(() => {
        queue.running.delete(item.owner)
        pump(queue)
        settle(queue)
      })
    }
  }

  function wait(queue: TraceQueue, item: Item): void {
    if (queue.running.has(item.owner) || queue.waiting.some((other) => other.owner === item.owner)) return
    queue.failed.delete(item.owner)
    queue.waiting.push(item)
    pump(queue)
  }

  const traceItem = (experimentId: string, renderId: string): Item =>
    ({ kind: 'trace', experimentId, renderId, owner: `${renderId}.trace`, outputId: attempt('trace'), cancelled: false })
  const segmentItem = (experimentId: string, renderId: string, mask: { id: string; phrase: string }): Item =>
    ({ kind: 'segment', experimentId, renderId, owner: `${renderId}.mask.${mask.id}`, outputId: attempt(`mask-${mask.id}`), cancelled: false, mask })

  async function stateOf(queue: TraceQueue, experimentId: string): Promise<MergeTraceState> {
    const runs = runsOf(queue)
    return {
      queued: queue.waiting.filter(onExperiment(experimentId)).length,
      running: [...queue.running.values()].filter(onExperiment(experimentId)).map((entry) => ({ kind: entry.kind, renderId: entry.renderId, mask: entry.mask?.id ?? null, ownerId: entry.owner, job: runs.get(entry.owner) })),
      problems: [...queue.failed.values()].filter(({ item }) => item.experimentId === experimentId).map(({ item, error }) => ({ renderId: item.renderId, phrase: item.mask?.phrase ?? null, error })),
    }
  }

  /** Stops queued items (a trace records it on its render) and live runs. */
  async function stop(queue: TraceQueue, entries: Item[], reason: string | null): Promise<void> {
    const runs = runsOf(queue)
    await Promise.all(entries.map(async (entry) => {
      if (queue.running.has(entry.owner)) { entry.cancelled = true; entry.reason = reason; await runs.cancel(entry.owner); return }
      queue.waiting = queue.waiting.filter((other) => other !== entry)
      if (entry.kind === 'trace') await setTrace(queue, entry, { status: 'cancelled', error: reason }).catch(() => {})
    }))
    settle(queue)
  }

  return {
    /** Queues the trace of a finished render (again when it has one: the new trace replaces the old). */
    async trace(experimentId: string, renderId: string): Promise<MergeRender> {
      const queue = await queueOf()
      const [experiment, render] = await Promise.all([experimentOf(queue, experimentId), renderOf(queue, experimentId, renderId)])
      if (render.status !== 'complete') throw new Error('Only a finished render can be traced.')
      if (!experiment.architecture) throw new Error('Add a model source first: the architecture comes from it.')
      traceSpec(experiment.architecture, { grid: 1, buckets: 1 })
      if (queue.running.has(`${renderId}.trace`) || queue.waiting.some((entry) => entry.owner === `${renderId}.trace`)) return render
      const updated = await queue.store.updateRender(experimentId, renderId, (current) => ({ ...current, trace: { status: 'queued', error: null, createdAt: Date.now(), bytes: null } }))
      wait(queue, traceItem(experimentId, renderId))
      return updated
    },

    /** Queues SAM 3 on a finished render's picture for a phrase; the mask appears on the render when it is found. */
    async segment(experimentId: string, renderId: string, phrase: string): Promise<{ mask: string }> {
      const queue = await queueOf()
      const render = await renderOf(queue, experimentId, renderId)
      const words = phrase.trim()
      if (!words) throw new Error('Say what to find in the picture.')
      if (render.status !== 'complete') throw new Error('Only a finished render can be segmented.')
      const known = (render.masks ?? []).length
      if (known >= MASKS_MAX) throw new Error(`A render holds at most ${MASKS_MAX} regions. Delete some first.`)
      const mask = { id: uuidv7(), phrase: words.slice(0, queue.policies.validation.labelChars) }
      wait(queue, segmentItem(experimentId, renderId, mask))
      return { mask: mask.id }
    },

    /** Stops traces and segmentations: one render's or all of the experiment's. Returns how many stopped. */
    async cancel(experimentId: string, renderId?: string): Promise<number> {
      const queue = await queueOf()
      const entries = [...queue.waiting, ...queue.running.values()].filter((entry) => entry.experimentId === experimentId && (renderId === undefined || entry.renderId === renderId))
      await stop(queue, entries, null)
      for (const [owner, entry] of queue.failed) if (entry.item.experimentId === experimentId && (renderId === undefined || entry.item.renderId === renderId)) queue.failed.delete(owner)
      return entries.length
    },

    /** Traces a restart left queued or running read as cancelled: no run is live for them. */
    async resume(experimentId: string): Promise<void> {
      const queue = await queueOf()
      for (const render of await queue.store.renders(experimentId)) {
        const status = render.trace?.status
        if ((status !== 'queued' && status !== 'running') || queue.running.has(`${render.id}.trace`) || queue.waiting.some((entry) => entry.owner === `${render.id}.trace`)) continue
        await setTrace(queue, { experimentId, renderId: render.id }, { status: 'cancelled', error: 'Interrupted by a restart.' }).catch(() => {})
      }
    },

    async state(experimentId: string): Promise<MergeTraceState> {
      return await stateOf(await queueOf(), experimentId)
    },

    async idle(experimentId: string, ms: number, signal?: AbortSignal): Promise<MergeTraceState> {
      const queue = await queueOf()
      const busy = () => queue.waiting.some(onExperiment(experimentId)) || [...queue.running.values()].some(onExperiment(experimentId))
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
      return await stateOf(queue, experimentId)
    },

    job(ownerId: string): ImageJob | null {
      const active = registry.get(ownerId)
      return active ? structuredClone(active.job) : null
    },

    /** The workspace closed or locked: runs stop; the traces they were making read as cancelled. */
    async cancelAll(reason = 'The workspace closed.', workspaceId?: string): Promise<void> {
      const stopped = [...queues.values()].filter((queue) => workspaceId === undefined || queue.id === workspaceId)
      for (const queue of stopped) {
        const waiting = queue.waiting
        queue.waiting = []
        await Promise.all(waiting.filter((entry) => entry.kind === 'trace').map((entry) => setTrace(queue, entry, { status: 'cancelled', error: reason }).catch(() => {})))
        for (const entry of queue.running.values()) Object.assign(entry, { cancelled: true, reason })
      }
      await Promise.all(stopped.map((queue) => runsOf(queue).cancelAll(reason, queue.id)))
      for (const queue of stopped) settle(queue)
    },

    /** The NSFW setting turned off: stop this workspace's runs on now-hidden models. */
    async cancelBlocked(workspaceId: string, blocked: Parameters<ReturnType<typeof createImageRuns>['cancelBlocked']>[1]): Promise<void> {
      const queue = queues.get(workspaceId)
      if (queue) await runsOf(queue).cancelBlocked(workspaceId, blocked)
    },
  }
}

export const mergeTraces = createMergeTraces(
  { ...defaultImageRunDeps, store: mergeStore as TraceStore, weightroom },
  processSingleton('model-studio.merge.trace.queue', () => new Map<string, TraceQueue>()),
  // the merge queue's registry: a trace run shows in the same run lists and is stopped with the merge work
  processSingleton('model-studio.merge.imageRuns', () => new Map()),
)

// Runs write into the open workspace: stop them before it changes or locks.
beforeWorkspaceChange((storeId) => mergeTraces.cancelAll('The workspace closed.', storeId))

// The workspace turned NSFW off: stop its runs on now-hidden models.
modelPolicyEnforcer.onBlocked('model-studio-merge-trace', (workspaceId, blocked) => mergeTraces.cancelBlocked(workspaceId, blocked))

// ---- The functions behind the API and the Merge agent's tools (`fn(merge, input)`, as service.ts) ---------------------

const storeOf = (merge: MergeBackend) => merge.store as TraceStore

const requireRender = async (merge: MergeBackend, id: string, renderId: string): Promise<MergeRender> => {
  const render = (await merge.store.renders(id)).find((entry) => entry.id === renderId)
  if (!render) throw new Error('This render no longer exists.')
  return render
}

/** Draws a finished render again with the tracer on; it runs after this call returns and its progress is on the render's `trace`. */
export const traceRender = (_merge: MergeBackend, input: { id: string; render: string }): Promise<MergeRender> => mergeTraces.trace(input.id, input.render)

/** Stops traces and segmentations (one render's, or all of the experiment's). */
export const cancelTrace = async (_merge: MergeBackend, input: { id: string; render?: string }) => ({ cancelled: await mergeTraces.cancel(input.id, input.render) })

/** SAM 3 finds `phrase` in a finished render's picture; the region (a mask) appears on the render when found. */
export const segmentRender = (_merge: MergeBackend, input: { id: string; render: string; phrase: string }) => mergeTraces.segment(input.id, input.render, input.phrase)

/** Keeps a hand-drawn region (a PNG, white = the region) on a render. */
export async function drawMask(merge: MergeBackend, input: { id: string; render: string; png: Uint8Array; phrase?: string }): Promise<MergeMask> {
  const store = storeOf(merge)
  const render = await requireRender(merge, input.id, input.render)
  if (!isCompletePng(input.png)) throw new Error('The drawing is not a valid PNG image.')
  if (input.png.byteLength > DRAWN_MASK_BYTES) throw new Error(`The drawing is larger than the ${Math.floor(DRAWN_MASK_BYTES / 1_000_000)} MB limit.`)
  const size = pngSize(input.png)
  if (!(size.width > 0 && size.height > 0)) throw new Error('The drawing has no size.')
  const raster = decodePng(input.png)
  if (raster && !maskBounds(raster)) throw new Error('The drawing is empty: paint the region white.')
  if ((render.masks ?? []).length >= MASKS_MAX) throw new Error(`A render holds at most ${MASKS_MAX} regions. Delete some first.`)
  const mask: MergeMask = { id: uuidv7(), phrase: (input.phrase ?? 'drawn').trim().slice(0, 200) || 'drawn', source: 'drawn', createdAt: Date.now() }
  await store.writeMask(input.id, input.render, mask.id, input.png)
  await store.updateRender(input.id, input.render, (current) => ({ ...current, masks: [...(current.masks ?? []), mask] }))
  return mask
}

/** Removes a region and its file. */
export async function deleteMask(merge: MergeBackend, input: { id: string; render: string; mask: string }) {
  const render = await requireRender(merge, input.id, input.render)
  if (!(render.masks ?? []).some((entry) => entry.id === input.mask)) throw new Error('This region no longer exists.')
  await merge.store.updateRender(input.id, input.render, (current) => ({ ...current, masks: (current.masks ?? []).filter((entry) => entry.id !== input.mask) }))
  await storeOf(merge).deleteMask(input.id, input.render, input.mask)
  return { ok: true as const }
}

/** A render's trace as the store keeps it (its header and the maps), or null when it has none. */
export const readTrace = (merge: MergeBackend, input: { id: string; render: string }) => storeOf(merge).readTrace(input.id, input.render)

/** Traces and regions that are running, queued or went wrong for an experiment (stale traces from a restart are settled first). */
export async function traceState(_merge: MergeBackend, input: { id: string }): Promise<MergeTraceState> {
  await mergeTraces.resume(input.id)
  return await mergeTraces.state(input.id)
}

/** Waits until the experiment has no trace or segmentation queued or running, or `ms` passed, or `signal` aborted. */
export const idleTraces = (_merge: MergeBackend, input: { id: string; ms: number; signal?: AbortSignal }) => mergeTraces.idle(input.id, input.ms, input.signal)

// ---- Reading a trace on the server (the agent's tools; the page decodes the same bytes itself) ------------------------------

export type RenderActivations = {
  render: string
  mask: string | null
  bucket: number | null
  arch: string
  /** the render whose trace the cells are set against, or null */
  baseline: string | null
  /** the trace's numbers per block × element (and per block): against the element's average, or against the baseline */
  cells: TraceCells
  /** work inside the region against outside it, when a mask was given */
  region: MergeRegionAttribution | null
  /** the cells ranked by what they do for the picture, or for the region when one was given */
  ranked: ActivationCell[]
}

/** The architecture view the traced model component is edited in. */
function modelView(experiment: MergeExperiment) {
  if (!experiment.architecture) throw new Error('Add a model source first: the architecture comes from it.')
  return architectureView(experiment.architecture, 'model', experiment.blocks.model ?? [])
}

type ActivationInput = { id: string; render: string; mask?: string | null; bucket?: number | null; baseline?: string | null }

async function activationSource(merge: MergeBackend, input: ActivationInput) {
  const experiment = await merge.store.experiment(input.id)
  if (!experiment) throw new Error('This experiment no longer exists.')
  const stored = await readTrace(merge, input)
  if (!stored) throw new Error('This render has no trace yet: trace it first.')
  const view = modelView(experiment)
  const bucket = input.bucket ?? null
  if (bucket !== null && !(Number.isInteger(bucket) && bucket >= 0 && bucket < stored.header.buckets)) throw new Error(`The trace has step buckets 0 to ${stored.header.buckets - 1}.`)
  if (input.mask && input.baseline) throw new Error('Use a region or a baseline, not both: a region is set against the rest of its own picture.')
  let cells = traceCells(view, stored.header, bucket)
  if (input.baseline) {
    if (input.baseline === input.render) throw new Error('A trace cannot be its own baseline: pick another traced render.')
    const baseline = await readTrace(merge, { id: input.id, render: input.baseline })
    if (!baseline) throw new Error(`Render ${input.baseline} has no trace yet: trace it first to compare with it.`)
    cells = traceContrast(view, stored.header, baseline.header, bucket)
  }
  let region: MergeRegionAttribution | null = null
  if (input.mask) {
    const png = await storeOf(merge).readMask(input.id, input.render, input.mask)
    const raster = png ? decodePng(png) : null
    if (!raster) throw new Error('This region has no readable mask.')
    region = regionAttribution(view, decodeTrace(stored.header, stored.bin), maskGrid(raster, stored.header.grid), { mask: input.mask, bucket })
  }
  return { view, header: stored.header, cells, region, bucket }
}

/** Which blocks and elements work for a render's picture (or, with a mask, for that region), ranked. */
export async function renderActivations(merge: MergeBackend, input: ActivationInput): Promise<RenderActivations> {
  const { view, header, cells, region, bucket } = await activationSource(merge, input)
  return { render: input.render, mask: input.mask ?? null, bucket, arch: header.arch, baseline: cells.baseline, cells, region, ranked: rankedCells(view, region ?? cells) }
}

/** "Take these weights": a weight matrix that is `value` on the cells that work for the render (or its region) and `rest` elsewhere. */
export async function takeWeights(
  merge: MergeBackend,
  input: ActivationInput & { top?: number | null; threshold?: number | null; value?: number; rest?: number; soft?: boolean },
): Promise<MergeWeights> {
  const { view, cells, region } = await activationSource(merge, input)
  return weightsFromActivation(view, region ?? cells, {
    top: input.top ?? null, threshold: input.threshold ?? null, value: input.value ?? 1, rest: input.rest ?? 0, soft: input.soft,
  })
}
