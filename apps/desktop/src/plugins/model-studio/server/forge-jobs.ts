import type { ActiveImageInference } from '~/lib/image-inference/config'
import type { ImageJob } from '~/lib/image-runs/types'
import type { AppPolicies } from '~/lib/policies/schema'
import { uuidv7 } from '~/lib/ids'
import { agentDocStore } from '~/server/agent-docs/store'
import type { WorkflowImage, WorkflowValue } from '~/server/comfy/workflows'
import { createImageRuns, defaultImageRunDeps, type ImageRunDeps, type ImageRunRegistry } from '~/server/image-runs/runner'
import { ensureSupportStage } from '~/server/image-runs/support'
import { modelPolicyEnforcer } from '~/server/models-policy/enforce'
import { processSingleton } from '~/server/process-singleton'
import { beforeWorkspaceChange } from '~/server/workspaces/session'
import { renderImage } from '../contracts/storage'
import type { Feature, ForgeComposeSpec, ForgeRender, ForgeSetup, TraceHeader } from '../contracts/types'
import type { ForgeComposed, ForgeJobs, ForgeProblem, ForgeQueueState, ForgeStore, ForgeWork, ForgeWorkKind } from './context'
import { composeSpec, type VirtualDraft } from '../domain/forge'
import { FORGE_MASKS, FORGE_WORKFLOW, forgeInference, planRender, type PlannedForge } from './plan'
import { forgeStore } from './session-store'

/**
 * The work queue of LoRA Forge. Every queued run is one ComfyUI run through the shared image runner: a render
 * (`qwen-image-forge`, the session's rack applied by the forge runtime), the trace of a finished render (the same recipe
 * and seed with the tracer on and the masks of its segmented features), one feature's mask (`forge-features`, SAM 3) or a
 * composed LoRA (`forge-compose`, no model). A workspace runs `studio.concurrency` of them at a time, oldest first, after
 * the request that queued them has returned: the store, the policies and the workspace id of that request are captured
 * with the queue, so a hundred explore renders keep running when the agent's turn is over. A render is recorded as queued
 * before it waits and as running when it starts; a planning error fails that render only, never the queue. Traces,
 * masks and composes are not recorded anywhere until they finish: while they run they show in the queue's state, and a
 * failure stays in `problems` (this process only) until the run is retried.
 */

const FEATURES_WORKFLOW = 'forge-features'
const COMPOSE_WORKFLOW = 'forge-compose'
/** The stage of models/comfyui.json that holds SAM 3 and what it needs. */
const ANALYSIS_STAGE = 'image-analysis'

export type ForgeJobDeps = ImageRunDeps & {
  /** The store of the request the queue is started from; the queue captures it. */
  store: ForgeStore
  /** The engine a setup resolves to (the session's model; the rack's LoRAs are the forge runtime's, not the engine's). */
  inference: (setup: ForgeSetup) => Promise<ActiveImageInference>
  /** Waits for a stage of models/comfyui.json to be in Weightroom (downloading it, with progress); the default fetches it. */
  stage?: typeof ensureSupportStage
}

/** What a queued item makes; `owner` is the run's id (the render's own for a render). */
type Item = {
  kind: ForgeWorkKind
  sessionId: string
  renderId: string | null
  owner: string
  outputId: string
  cancelled: boolean
  reason?: string | null
  /** A render: trace it once it is finished. */
  trace?: boolean
  feature?: Pick<Feature, 'id' | 'phrase'>
  compose?: { spec: ForgeComposeSpec; resolve: (file: ForgeComposed) => void; reject: (error: Error) => void }
}

/** A workspace's queue: state only (it lives in a process singleton), the code is rebuilt from the deps on every use. */
export type ForgeQueue = {
  id: string
  store: ForgeStore
  policies: AppPolicies
  waiting: Item[]
  running: Map<string, Item>
  /** Failed traces, masks and composes of this process, by owner id. */
  failed: Map<string, { item: Item; error: string }>
  /** Called whenever something finished or stopped, to settle `idle` waits. */
  watchers: Set<() => void>
}

function describe(error: unknown, policies: AppPolicies): string {
  const text = error instanceof Error ? error.message : 'The run failed.'
  return text.slice(0, policies.validation.errorChars)
}

const textOf = (bytes: Uint8Array) => new TextDecoder().decode(bytes)

export function createForgeJobs(deps: ForgeJobDeps, queues: Map<string, ForgeQueue> = new Map(), registry: ImageRunRegistry = new Map()) {
  /** Runner deps for one workspace: its captured id and policies, and (for a run about to start) what it waits for first. */
  const runsOf = (queue: ForgeQueue, prepare?: ImageRunDeps['prepare']) =>
    createImageRuns({ ...deps, workspaceId: () => queue.id, policies: async () => queue.policies, ...prepare && { prepare } }, registry)

  /** SAM 3 needs its stage before a mask run; an engine run needs its engine's support files and model conversion, which the forge workflow shares with the engine's generate workflow. */
  const prepareFor = (support: string | null): NonNullable<ImageRunDeps['prepare']> => async (input, signal, report) => {
    if (input.workflow === FEATURES_WORKFLOW) {
      await (deps.stage ?? ensureSupportStage)('Dissect', ANALYSIS_STAGE, signal, report)
      return {}
    }
    if (input.workflow === COMPOSE_WORKFLOW || !support) return {}
    return await deps.prepare?.({ workflow: support, parameters: input.parameters }, signal, report)
  }

  /** The queue of the workspace this request works in, bound to its store and policies from now on. */
  async function queueOf(): Promise<ForgeQueue> {
    const policies = await deps.policies()
    const [store, id] = await Promise.all([deps.store.capture(policies), Promise.resolve(deps.workspaceId())])
    let queue = queues.get(id)
    if (!queue) queues.set(id, queue = { id, store, policies, waiting: [], running: new Map(), failed: new Map(), watchers: new Set() })
    queue.store = store
    queue.policies = policies
    return queue
  }

  const settle = (queue: ForgeQueue) => { for (const watcher of [...queue.watchers]) watcher() }
  const onSession = (sessionId: string) => (item: Item) => item.sessionId === sessionId

  /** A render's run: its engine, the parameters the forge workflow declares and the masks of its features when tracing. */
  async function planOf(queue: ForgeQueue, render: ForgeRender, trace?: { features: Feature[] }): Promise<{ planned: PlannedForge; images: Record<string, WorkflowImage> }> {
    const { store, policies } = queue
    const definition = await deps.loadWorkflow(FORGE_WORKFLOW)
    const inference = await deps.inference(render.recipe.setup)
    const planned = planRender(inference, render.recipe, policies, new Set(Object.keys(definition.parameters)), trace && { name: render.id, features: trace.features }, await previewedDraft(store, render))
    const images: Record<string, WorkflowImage> = {}
    for (const [index, feature] of (trace?.features ?? []).entries()) {
      const mask = await store.readMask(render.session, render.id, feature.id)
      if (!mask) throw new Error(`The mask of "${feature.name}" is missing; segment the features again.`)
      images[`mask_${index + 1}`] = { name: `mask-${index + 1}.png`, bytes: mask }
    }
    return { planned, images }
  }

  /** The draft a preview render shows, as a virtual LoRA over its source LoRAs (the rack it was queued with), as the draft is now. */
  async function previewedDraft(store: ForgeQueue['store'], render: ForgeRender): Promise<VirtualDraft | undefined> {
    if (!render.recipe.draft) return undefined
    const session = await store.session(render.session)
    const draft = session?.drafts.find((item) => item.id === render.recipe.draft)
    if (!session || !draft) throw new Error('The draft this preview shows is gone.')
    const sources = render.recipe.rack
    return { spec: composeSpec(draft, session.signatures, sources.map((lora) => ({ name: lora.lora, sha256: lora.sha256 }))), sources, strength: draft.form.strength }
  }

  /** Runs one queued item to its end. Never throws: whatever goes wrong is that item's failure. */
  async function run(queue: ForgeQueue, item: Item): Promise<void> {
    const stopped = (status: 'failed' | 'cancelled', error: string | null) => failed(queue, item, status, error)
    try {
      if (item.kind === 'render') await runRender(queue, item)
      else if (item.kind === 'trace') await runTrace(queue, item)
      else if (item.kind === 'features') await runFeature(queue, item)
      else await runCompose(queue, item)
    } catch (error) {
      await stopped('failed', describe(error, queue.policies))
    }
  }

  /** Records an item's end without a result: a render on its record, anything else in `failed` (a compose's waiter hears of it). */
  async function failed(queue: ForgeQueue, item: Item, status: 'failed' | 'cancelled', error: string | null): Promise<void> {
    if (item.kind === 'render') {
      await queue.store.failRender(item.sessionId, item.renderId!, status, error).then(() => {}, () => {})
      return
    }
    if (item.kind === 'compose') item.compose?.reject(new Error(error ?? 'The compose was stopped.'))
    else if (status === 'failed') queue.failed.set(item.owner, { item, error: error ?? 'The run failed.' })
  }

  async function runRender(queue: ForgeQueue, item: Item): Promise<void> {
    const { store } = queue
    const render = await store.render(item.sessionId, item.renderId!)
    // thrown out, cancelled or run meanwhile: nothing left to do
    if (!render || render.status !== 'queued') return
    if (item.cancelled) return await failed(queue, item, 'cancelled', item.reason ?? null)
    const { planned } = await planOf(queue, render)
    if (item.cancelled) return await failed(queue, item, 'cancelled', item.reason ?? null)
    await store.startRender(item.sessionId, render.id, { workflow: planned.workflow, parameters: planned.parameters })
    if (item.cancelled) return await failed(queue, item, 'cancelled', item.reason ?? null)
    try {
      const runs = runsOf(queue, prepareFor(planned.support))
      const started = await runs.start({
        ownerId: item.owner, outputId: item.outputId, kind: 'generate', models: planned.models,
        input: async () => ({ workflow: planned.workflow, parameters: { ...planned.parameters } }),
        complete: async (png, recorded) => {
          await store.completeRender(item.sessionId, render.id, png, { ...recorded, ...planned.notes })
          return { store: store.source, path: renderImage(item.sessionId, render.id) }
        },
        fail: async (status, error) => { await store.failRender(item.sessionId, render.id, status === 'error' ? 'failed' : 'cancelled', error) },
      })
      // stopped while the run was being started: it is live now, so it is cancelled like any other
      if (item.cancelled) await runs.cancel(item.owner)
      await started.finished
    } catch (error) {
      // refused before it started (the NSFW setting hides a model): the render records why
      return await failed(queue, item, 'failed', describe(error, queue.policies))
    }
    if (item.trace && !item.cancelled && (await store.render(item.sessionId, render.id))?.status === 'complete') {
      wait(queue, traceItem(item.sessionId, render.id))
    }
  }

  async function runTrace(queue: ForgeQueue, item: Item): Promise<void> {
    const { store } = queue
    const render = await store.render(item.sessionId, item.renderId!)
    if (!render || render.status !== 'complete') throw new Error('Only a finished render can be traced.')
    if (item.cancelled) return
    // the features with a mask, in order: the workflow takes FORGE_MASKS of them
    const features = render.features.filter((feature) => feature.mask).slice(0, FORGE_MASKS)
    const { planned, images } = await planOf(queue, render, { features })
    if (item.cancelled) return
    const runs = runsOf(queue, prepareFor(planned.support))
    const started = await runs.start({
      ownerId: item.owner, outputId: item.outputId, kind: 'trace', models: planned.models,
      output: { name: 'trace', as: 'traces' },
      input: async () => ({ workflow: planned.workflow, parameters: { ...planned.parameters, ...images } as Record<string, WorkflowValue> }),
      collect: async (outputs) => {
        const trace = outputs[0]
        if (!trace?.bytes || !trace.companion) throw new Error('The trace came back without its header.')
        await store.writeTrace(item.sessionId, render.id, JSON.parse(textOf(trace.companion)) as TraceHeader, trace.bytes)
      },
      fail: async (status, error) => { if (status === 'error') queue.failed.set(item.owner, { item, error: error ?? 'The trace failed.' }) },
    })
    if (item.cancelled) await runs.cancel(item.owner)
    await started.finished
  }

  async function runFeature(queue: ForgeQueue, item: Item): Promise<void> {
    const { store, policies } = queue
    const feature = item.feature!
    const [render, image] = await Promise.all([store.render(item.sessionId, item.renderId!), store.readImage(item.sessionId, item.renderId!)])
    if (!render || !image) throw new Error('The render to segment is no longer there.')
    if (item.cancelled) return
    const started = await runsOf(queue, prepareFor(null)).start({
      ownerId: item.owner, outputId: item.outputId, kind: 'features',
      input: async () => ({ workflow: FEATURES_WORKFLOW, parameters: { image: { name: 'render.png', bytes: image }, phrase: feature.phrase, threshold: policies.studio.dissect.threshold } }),
      complete: async (png) => {
        await store.writeMask(item.sessionId, render.id, feature.id, png)
        await store.updateRender(item.sessionId, render.id, (current) => ({ ...current, features: current.features.map((candidate) => candidate.id === feature.id ? { ...candidate, mask: feature.id } : candidate) }))
      },
      fail: async (status, error) => { if (status === 'error') queue.failed.set(item.owner, { item, error: error ?? 'The segmentation failed.' }) },
    })
    if (item.cancelled) await runsOf(queue).cancel(item.owner)
    await started.finished
  }

  async function runCompose(queue: ForgeQueue, item: Item): Promise<void> {
    const compose = item.compose!
    if (item.cancelled) return compose.reject(new Error(item.reason ?? 'The compose was stopped.'))
    const runs = runsOf(queue, prepareFor(null))
    const started = await runs.start({
      ownerId: item.owner, outputId: item.outputId, kind: 'compose',
      output: { name: 'file', as: 'files' },
      input: async () => ({ workflow: COMPOSE_WORKFLOW, parameters: { spec: JSON.stringify(compose.spec) } }),
      collect: async (outputs) => {
        const file = outputs[0]
        if (!file) throw new Error('The compose wrote no file.')
        compose.resolve({ filename: file.filename, subfolder: file.subfolder })
      },
      fail: async (status, error) => { compose.reject(new Error(error ?? (status === 'cancelled' ? 'The compose was stopped.' : 'The compose failed.'))) },
    })
    if (item.cancelled) await runs.cancel(item.owner)
    await started.finished
  }

  /** Starts waiting items, oldest first, up to the workspace's concurrency. */
  function pump(queue: ForgeQueue): void {
    while (queue.running.size < Math.max(1, queue.policies.studio.concurrency) && queue.waiting.length) {
      const item = queue.waiting.shift()!
      queue.running.set(item.owner, item)
      void run(queue, item).finally(() => {
        queue.running.delete(item.owner)
        pump(queue)
        settle(queue)
      })
    }
  }

  const renderItem = (sessionId: string, renderId: string, trace = false): Item =>
    ({ kind: 'render', sessionId, renderId, owner: renderId, outputId: 'render', cancelled: false, trace })
  // traces and masks can run again on the same render: each attempt has its own output id, since Conductor answers a
  // job id it has seen with that job (a failed trace would otherwise fail again without running)
  const attempt = (prefix: string) => `${prefix}-${uuidv7()}`
  const traceItem = (sessionId: string, renderId: string): Item =>
    ({ kind: 'trace', sessionId, renderId, owner: `${renderId}.trace`, outputId: attempt('trace'), cancelled: false })
  const featureItem = (sessionId: string, renderId: string, feature: Pick<Feature, 'id' | 'phrase'>): Item =>
    ({ kind: 'features', sessionId, renderId, owner: `${renderId}.mask.${feature.id}`, outputId: attempt(`mask-${feature.id}`), cancelled: false, feature: { id: feature.id, phrase: feature.phrase } })

  /** Puts an item in line (once: one already waiting or running keeps its place). */
  function wait(queue: ForgeQueue, item: Item): void {
    if (queue.running.has(item.owner) || queue.waiting.some((other) => other.owner === item.owner)) return
    queue.failed.delete(item.owner)
    queue.waiting.push(item)
    pump(queue)
  }

  async function stateOf(queue: ForgeQueue, sessionId: string): Promise<ForgeQueueState> {
    const runs = runsOf(queue)
    const renders = await queue.store.renders(sessionId)
    const problems: ForgeProblem[] = [...queue.failed.values()].filter(({ item }) => item.sessionId === sessionId).map(({ item, error }) => ({ renderId: item.renderId ?? '', kind: item.kind, error }))
    return {
      queued: queue.waiting.filter(onSession(sessionId)).length,
      running: [...queue.running.values()].filter(onSession(sessionId)).map((item) => ({ renderId: item.renderId ?? '', kind: item.kind, ownerId: item.owner, job: runs.get(item.owner) })),
      failed: renders.filter((render) => render.status === 'failed').length + problems.length,
      problems,
    }
  }

  /** Stops queued and running work (all of a session's, or one render's); returns how many stopped. */
  async function cancelWork(queue: ForgeQueue, sessionId: string, target?: { renderId: string }): Promise<number> {
    const matches = (item: Item) => item.sessionId === sessionId && (!target || item.renderId === target.renderId)
    const queued = queue.waiting.filter(matches)
    queue.waiting = queue.waiting.filter((item) => !matches(item))
    await Promise.all(queued.map((item) => failed(queue, item, 'cancelled', null)))
    const running = [...queue.running.values()].filter(matches)
    const runs = runsOf(queue)
    // one still planning is stopped at its next step; one with a live run is cancelled in ComfyUI
    await Promise.all(running.map(async (item) => { item.cancelled = true; await runs.cancel(item.owner) }))
    for (const [owner, entry] of queue.failed) if (matches(entry.item)) queue.failed.delete(owner)
    settle(queue)
    return queued.length + running.length
  }

  return {
    async enqueue(sessionId: string, work: readonly ForgeWork[]): Promise<{ renderId: string }[]> {
      const queue = await queueOf()
      const { store } = queue
      if (!work.length) throw new Error('There is nothing to queue.')
      if (!(await store.session(sessionId))) throw new Error('This session no longer exists.')
      const renders = await store.addRenders(sessionId, work.map(({ id, recipe, label, tags }) => ({ id, recipe, label, tags })))
      renders.forEach((render, index) => wait(queue, renderItem(sessionId, render.id, work[index].trace)))
      return renders.map((render) => ({ renderId: render.id }))
    },

    async cancel(sessionId: string, target?: { renderId: string }): Promise<number> {
      return await cancelWork(await queueOf(), sessionId, target)
    },

    async retry(sessionId: string, renderId: string): Promise<void> {
      const queue = await queueOf()
      const render = await queue.store.render(sessionId, renderId)
      if (render && (render.status === 'failed' || render.status === 'cancelled')) {
        await queue.store.requeueRender(sessionId, renderId)
        wait(queue, renderItem(sessionId, renderId))
        return
      }
      // the render is fine: its failed trace and mask runs go again
      for (const { item } of [...queue.failed.values()].filter((entry) => entry.item.sessionId === sessionId && entry.item.renderId === renderId)) wait(queue, { ...item, outputId: attempt(item.kind === 'trace' ? 'trace' : `mask-${item.feature?.id}`), cancelled: false })
    },

    async trace(sessionId: string, renderId: string): Promise<void> {
      const queue = await queueOf()
      const render = await queue.store.render(sessionId, renderId)
      if (!render) throw new Error('This render no longer exists.')
      if (render.status !== 'complete' || !render.image) throw new Error('Only a finished render can be traced.')
      wait(queue, traceItem(sessionId, renderId))
    },

    async dissect(sessionId: string, renderId: string, features: readonly { name: string; phrase: string }[]): Promise<Feature[]> {
      const queue = await queueOf()
      const { store, policies } = queue
      const render = await store.render(sessionId, renderId)
      if (!render) throw new Error('This render no longer exists.')
      if (render.status !== 'complete' || !render.image) throw new Error('Only a finished render can be dissected.')
      if (!features.length) throw new Error('Name at least one feature.')
      const named = new Map<string, { name: string; phrase: string }>()
      for (const feature of features) named.set(feature.name.trim().toLowerCase(), { name: feature.name.trim(), phrase: feature.phrase.trim() })
      for (const { name, phrase } of named.values()) if (!name || !phrase) throw new Error('A feature needs a name and a phrase.')
      const updated = await store.updateRender(sessionId, renderId, (current) => {
        const next = [...current.features]
        for (const { name, phrase } of named.values()) {
          const known = next.findIndex((feature) => feature.name.toLowerCase() === name.toLowerCase())
          if (known >= 0) next[known] = { ...next[known], phrase }
          else next.push({ id: uuidv7(), name, phrase, mask: null, score: null, note: '' })
        }
        if (next.length > policies.studio.dissect.featuresMax) throw new Error(`A render holds at most ${policies.studio.dissect.featuresMax} features; this would make ${next.length}.`)
        return { ...current, features: next }
      })
      for (const { name } of named.values()) {
        const feature = updated.features.find((candidate) => candidate.name.toLowerCase() === name.toLowerCase())!
        wait(queue, featureItem(sessionId, renderId, feature))
      }
      return updated.features
    },

    async segment(sessionId: string, renderId: string, features: readonly Pick<Feature, 'id' | 'phrase'>[]): Promise<void> {
      const queue = await queueOf()
      const render = await queue.store.render(sessionId, renderId)
      if (!render) throw new Error('This render no longer exists.')
      if (render.status !== 'complete' || !render.image) throw new Error('Only a finished render can be segmented.')
      for (const feature of features) wait(queue, featureItem(sessionId, renderId, feature))
    },

    async compose(sessionId: string, spec: ForgeComposeSpec): Promise<ForgeComposed> {
      const queue = await queueOf()
      return await new Promise<ForgeComposed>((resolve, reject) => {
        wait(queue, { kind: 'compose', sessionId, renderId: null, owner: `compose.${uuidv7()}`, outputId: 'compose', cancelled: false, compose: { spec, resolve, reject } })
      })
    },

    async resume(sessionId: string): Promise<void> {
      const queue = await queueOf()
      for (const render of await queue.store.pending(sessionId)) {
        if (queue.running.has(render.id) || queue.waiting.some((item) => item.owner === render.id)) continue
        if (render.status === 'running') {
          // left running by a process that ended: no run is live for it, so it goes back to the queue
          try {
            await queue.store.failRender(sessionId, render.id, 'cancelled', 'Interrupted by a restart.')
            await queue.store.requeueRender(sessionId, render.id)
          } catch { continue }
        }
        wait(queue, renderItem(sessionId, render.id))
      }
      pump(queue)
    },

    async state(sessionId: string): Promise<ForgeQueueState> {
      return await stateOf(await queueOf(), sessionId)
    },

    async idle(sessionId: string, ms: number, signal?: AbortSignal): Promise<ForgeQueueState> {
      const queue = await queueOf()
      const busy = () => queue.waiting.some(onSession(sessionId)) || [...queue.running.values()].some(onSession(sessionId))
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

    job(ownerId: string): ImageJob | null {
      const active = registry.get(ownerId)
      return active ? structuredClone(active.job) : null
    },
    list(): readonly ImageJob[] {
      return [...registry.values()].map((active) => structuredClone(active.job))
    },

    /** The workspace closed or locked: runs stop, queued renders stay queued until the session opens again. */
    async cancelAll(reason = 'The workspace closed.', workspaceId?: string): Promise<void> {
      const stopped = [...queues.values()].filter((queue) => workspaceId === undefined || queue.id === workspaceId)
      for (const queue of stopped) {
        // waiting renders stay queued in the store; waiting traces, masks and composes are not recorded, so they end here
        for (const item of queue.waiting) if (item.kind === 'compose') item.compose?.reject(new Error(reason))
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
  } satisfies ForgeJobs & { cancelBlocked: unknown }
}

export const forgeJobs = createForgeJobs(
  { ...defaultImageRunDeps, store: forgeStore, inference: async (setup) => forgeInference(setup, await agentDocStore.load()) },
  processSingleton('model-studio.queue', () => new Map<string, ForgeQueue>()),
  processSingleton('model-studio.imageRuns', () => new Map()),
)

// Runs write into the open workspace: stop them before it changes or locks.
beforeWorkspaceChange((storeId) => forgeJobs.cancelAll('The workspace closed.', storeId))

// The workspace turned NSFW off: stop its runs on now-hidden models.
modelPolicyEnforcer.onBlocked('model-studio', (workspaceId, blocked) => forgeJobs.cancelBlocked(workspaceId, blocked))
