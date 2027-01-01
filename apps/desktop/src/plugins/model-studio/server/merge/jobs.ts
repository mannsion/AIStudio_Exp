import type { ActiveImageInference, ImageInferenceConfig } from '~/lib/image-inference/config'
import { planGeneration } from '~/lib/image-inference/plan'
import { recipeNotes } from '~/lib/image-inference/recipe'
import type { ImageJob } from '~/lib/image-runs/types'
import { uuidv7 } from '~/lib/ids'
import type { AppPolicies } from '~/lib/policies/schema'
import { agentDocStore } from '~/server/agent-docs/store'
import { resolveGraph, resolveParameters, type WorkflowImage, type WorkflowValue } from '~/server/comfy/workflows'
import { createImageRuns, defaultImageRunDeps, runModels, type ImageRunDeps, type ImageRunRegistry } from '~/server/image-runs/runner'
import { modelPolicyEnforcer } from '~/server/models-policy/enforce'
import { processSingleton } from '~/server/process-singleton'
import { weightroom, type WeightroomClient } from '~/server/weightroom/client'
import { beforeWorkspaceChange } from '~/server/workspaces/session'
import type { MergeAnalysis, MergeCandidate, MergeExperiment, MergeRecipe, MergeRender, MergeSource, MergeRenderParameters } from '../../contracts/merge'
import { MERGE_ARCHITECTURES, componentStrip } from '../../domain/merge/architectures'
import { compileMergeRecipe, recipeJson } from '../../domain/merge/compile'
import { layoutSource } from '../../domain/merge/graph'
import type { MergeJobs, MergeSaved, MergeSaveSpec, MergeStore } from '../context'
import { setupSize } from '../plan'
import { analysisResult, engineReport } from './engine-client'
import { previewLayers } from './sources'
import { mergeStore, v2 } from './store'

/**
 * The work queue of Merge Exp. Every item is one ComfyUI run through the shared image runner, pinned to the merge worker
 * (the node pack's RAM cache lives in that one container): the merge of a candidate (`model-merge`, which keeps the merged
 * model in RAM and reports on it), a test render (the engine's own generate workflow with the recipe as its `merge`
 * parameter, so a dropped candidate is merged again by the render that needs it), an analysis (`model-merge-analyze`, which
 * streams the models tensor by tensor and keeps a result the engine serves) and a save (`model-merge-save`, which writes
 * the files into Weightroom's inbox). A workspace runs one at a time, oldest first, after the request that queued them has
 * returned: the store and policies of that request are captured with the queue.
 */

const MERGE_WORKFLOW = 'model-merge'
const SAVE_WORKFLOW = 'model-merge-save'
const ANALYZE_WORKFLOW = 'model-merge-analyze'
/** How often a running item's progress is written into its document (each write refreshes the page). */
const PROGRESS_MS = 1500

export type MergeJobDeps = ImageRunDeps & {
  store: MergeStore
  weightroom: () => WeightroomClient
  /** The engine a configured choice resolves to (loaded on use, as the forge's runs do). */
  inference: (config: ImageInferenceConfig) => Promise<ActiveImageInference>
}

/** What a queue item is: a candidate's merge, a test render, a save or an analysis. */
export type MergeItemKind = 'merge' | 'render' | 'save' | 'analyze'
/** What `watch` listeners are told: the item whose state just changed. */
export type MergeWatchChange = { kind: MergeItemKind; id: string }
type Listeners = Map<string, Set<(change: MergeWatchChange) => void>>

type Item = {
  kind: MergeItemKind
  experimentId: string
  /** The candidate (merge, save), render or analysis this item makes. */
  id: string
  owner: string
  outputId: string
  cancelled: boolean
  reason?: string | null
  lastWrite: number
  save?: { spec: MergeSaveSpec; resolve: (saved: MergeSaved) => void; reject: (error: Error) => void }
}

export type MergeQueue = { id: string; store: MergeStore; policies: AppPolicies; waiting: Item[]; running: Map<string, Item>; watchers: Set<() => void> }

/** The queue's state, with analyses among the running items (server/context.ts `MergeQueueState` lists three kinds). */
export type MergeQueueStateV2 = { queued: number; running: { kind: MergeItemKind; id: string; ownerId: string; job: ImageJob | null }[] }

/** What Merge Exp v2 adds to the queue beside `MergeJobs` (server/context.ts). `MergeJobsV2` is the queue `createMergeJobs` makes. */
export type MergeJobsExtras = {
  /** Queues the analysis the experiment's document holds as queued. */
  analyze(experimentId: string, analysisId: string): Promise<void>
  /** Calls `listener` whenever a candidate, render or analysis of the experiment is queued, starts, ends or is stopped; returns the function that stops listening. */
  watch(experimentId: string, listener: (change: MergeWatchChange) => void): () => void
  /** The compiled ComfyUI API graph (JSON text) of the experiment's engine generate workflow with the candidate's merge, ready to paste into ComfyUI. */
  exportWorkflow(experimentId: string, candidateId: string): Promise<string>
  /** Stops queued and running work: one candidate's merge, one render, one analysis, or the experiment's all. Returns how many stopped. */
  cancel(experimentId: string, target?: { candidate?: string; render?: string; analysis?: string }): Promise<number>
  state(experimentId: string): Promise<MergeQueueStateV2>
  idle(experimentId: string, ms: number, signal?: AbortSignal): Promise<MergeQueueStateV2>
}
export type MergeJobsV2 = Omit<MergeJobs, 'cancel' | 'state' | 'idle'> & MergeJobsExtras
/** A queue from the context (typed `MergeJobs`) as the queue `createMergeJobs` made. */
export const jobsV2 = (jobs: MergeJobs): MergeJobsV2 => jobs as unknown as MergeJobsV2

const describe = (error: unknown, policies: AppPolicies) => (error instanceof Error ? error.message : 'The run failed.').slice(0, policies.validation.errorChars)

/** The source a candidate's engine, model name and family come from: the model component's base, else its first input or kept source. */
export function anchorSource(experiment: Pick<MergeExperiment, 'sources'>, recipe: MergeRecipe): MergeSource | null {
  const component = recipe.model
  const id = component.mode === 'merge' ? component.base ?? component.inputs[0]?.source
    : component.mode === 'keep' ? component.source
    : component.mode === 'graph' ? layoutSource(component) : null
  return experiment.sources.find((source) => source.id === id) ?? experiment.sources.find((source) => source.feeds === 'model') ?? null
}

/** The compiled node recipe (JSON text) of a candidate; for a render the in-RAM copy may be the fast INT8 one, a save always re-merges at full precision. */
export async function compileCandidate(client: Pick<WeightroomClient, 'variants' | 'taxonomy'>, experiment: MergeExperiment, candidate: MergeCandidate, forSave: boolean): Promise<string> {
  const anchor = anchorSource(experiment, candidate.recipe)
  const layers = !forSave && candidate.recipe.output.preview === 'int8' ? await previewLayers(client, anchor?.family ?? null) : null
  return recipeJson(compileMergeRecipe({ experiment, recipe: candidate.recipe, candidate: candidate.id, label: `${experiment.name} · ${candidate.name}`, previewLayers: layers }))
}

/**
 * The spec the analysis node takes (`AIStudioMergeAnalyze` `spec` input): the analysis's sources as files of the library, a
 * contribution's candidate as the recipe `M` it streams (at full precision), the layout of the architecture and the sample
 * (the analysis's, else the policy's default).
 */
export async function compileAnalysisSpec(client: Pick<WeightroomClient, 'variants' | 'taxonomy'>, experiment: MergeExperiment, analysis: MergeAnalysis, defaultSample: number): Promise<string> {
  const { spec } = analysis
  if (!experiment.architecture) throw new Error('Add a model source first: the architecture comes from it.')
  const architecture = MERGE_ARCHITECTURES[experiment.architecture]
  const letters = spec.kind === 'compare' ? [...spec.members, spec.anchor, ...spec.base ? [spec.base] : []]
    : spec.kind === 'decompose' ? [spec.target, ...spec.parents, spec.base] : spec.members
  const sources: Record<string, unknown> = {}
  for (const letter of new Set(letters)) {
    const source = experiment.sources.find((item) => item.id === letter)
    if (!source) throw new Error(`Source ${letter} is no longer in this experiment.`)
    if (source.feeds !== spec.component) throw new Error(`"${source.name}" does not feed the ${spec.component.replace('_', ' ')}, so it cannot be analyzed with it.`)
    sources[letter] = { folder: source.folder, file: source.file, sha256: source.sha256 }
  }
  if (spec.kind === 'contribution') {
    const candidate = experiment.candidates.find((item) => item.id === spec.candidate)
    if (!candidate) throw new Error('The candidate to analyze no longer exists.')
    sources.M = { recipe: JSON.parse(await compileCandidate(client, experiment, candidate, true)) }
  }
  const checkpoint = architecture.layout === 'checkpoint'
  const prefix = checkpoint ? architecture.prefixes[spec.component] : ''
  return JSON.stringify({
    v: 1, kind: spec.kind, ...spec.component === 'model' ? {} : { component: spec.component }, tag: `${experiment.id}/${analysis.id}`,
    layout: architecture.layout, strip: checkpoint ? [prefix] : [...componentStrip(experiment.architecture, spec.component)], prefix, sources,
    members: spec.kind === 'decompose' ? spec.parents : spec.kind === 'compare' || spec.kind === 'contribution' ? spec.members : [],
    anchor: spec.kind === 'compare' ? spec.anchor : null, base: spec.kind === 'contribution' ? null : spec.base,
    target: spec.kind === 'decompose' ? spec.target : spec.kind === 'contribution' ? 'M' : null, parents: spec.kind === 'decompose' ? spec.parents : [],
    sample: spec.sample > 0 ? Math.min(1, spec.sample) : defaultSample, seed: 0, device: 'auto',
  })
}

export function createMergeJobs(deps: MergeJobDeps, queues: Map<string, MergeQueue> = new Map(), registry: ImageRunRegistry = new Map(), listeners: Listeners = new Map()) {
  const runsOf = (queue: MergeQueue) => createImageRuns({
    ...deps, workspaceId: () => queue.id, policies: async () => queue.policies,
    // a running item's progress is also kept in its document (throttled), so the page shows it without a run event
    announce: (workspaceId, job) => { deps.announce?.(workspaceId, job); progress(queue, job) },
  }, registry)

  async function queueOf(): Promise<MergeQueue> {
    const policies = await deps.policies()
    const [store, id] = await Promise.all([deps.store.capture(policies), Promise.resolve(deps.workspaceId())])
    let queue = queues.get(id)
    if (!queue) queues.set(id, queue = { id, store, policies, waiting: [], running: new Map(), watchers: new Set() })
    queue.store = store
    queue.policies = policies
    return queue
  }

  const settle = (queue: MergeQueue) => { for (const watcher of [...queue.watchers]) watcher() }
  /** Tells the experiment's `watch` listeners that an item changed state; a listener's own failure stays its own. */
  const notify = (experimentId: string, kind: MergeItemKind, id: string) => {
    for (const listener of [...listeners.get(experimentId) ?? []]) {
      try { listener({ kind, id }) } catch { /* the listener's concern */ }
    }
  }
  const onExperiment = (experimentId: string) => (item: Item) => item.experimentId === experimentId
  const attempt = (prefix: string) => `${prefix}-${uuidv7()}`

  /** Writes a running merge's or render's progress into its document, at most every PROGRESS_MS. */
  function progress(queue: MergeQueue, job: ImageJob) {
    const item = queue.running.get(job.ownerId)
    if (!item || item.kind === 'save' || !job.running || Date.now() - item.lastWrite < PROGRESS_MS) return
    item.lastWrite = Date.now()
    const value = { stage: job.stage, value: job.progress?.value ?? 0, max: job.progress?.max ?? 0 }
    const write = item.kind === 'merge'
      ? queue.store.updateExperiment(item.experimentId, (experiment) => ({ ...experiment, candidates: experiment.candidates.map((candidate) => candidate.id === item.id && candidate.status === 'merging' ? { ...candidate, progress: value } : candidate) }))
      : item.kind === 'analyze'
        ? queue.store.updateExperiment(item.experimentId, (experiment) => ({ ...experiment, analyses: (experiment.analyses ?? []).map((analysis) => analysis.id === item.id && analysis.status === 'running' ? { ...analysis, progress: value } : analysis) }))
        : queue.store.updateRender(item.experimentId, item.id, (render) => render.status === 'running' ? { ...render, progress: value } : render)
    void write.catch(() => {})
  }

  const setCandidate = (queue: MergeQueue, item: Item, change: (candidate: MergeCandidate) => MergeCandidate) =>
    queue.store.updateExperiment(item.experimentId, (experiment) => ({ ...experiment, candidates: experiment.candidates.map((candidate) => candidate.id === item.id ? change(candidate) : candidate) }))

  const setAnalysis = (queue: MergeQueue, item: Pick<Item, 'experimentId' | 'id'>, change: (analysis: MergeAnalysis) => MergeAnalysis) =>
    queue.store.updateExperiment(item.experimentId, (experiment) => ({ ...experiment, analyses: (experiment.analyses ?? []).map((analysis) => analysis.id === item.id ? change(analysis) : analysis) }))

  /** The first output a workflow declares (the node whose files the run collects). */
  async function firstOutput(workflow: string): Promise<string> {
    const name = Object.keys((await deps.loadWorkflow(workflow)).outputs)[0]
    if (!name) throw new Error(`Workflow '${workflow}' declares no output.`)
    return name
  }

  const experimentOf = async (queue: MergeQueue, experimentId: string) => {
    const experiment = await queue.store.experiment(experimentId)
    if (!experiment) throw new Error('This experiment no longer exists.')
    return experiment
  }

  async function configFor(experiment: MergeExperiment, model: string): Promise<ImageInferenceConfig> {
    if (!experiment.engine) throw new Error('This experiment has no image engine to run on yet. Add a model source first.')
    return { engine: experiment.engine, model, loras: [], vae: '', clipSkip: null, steps: null, edit: { use: 'generation' } }
  }

  // ---- Merge ------------------------------------------------------------------------------

  async function runMerge(queue: MergeQueue, item: Item): Promise<void> {
    const experiment = await experimentOf(queue, item.experimentId)
    const candidate = experiment.candidates.find((entry) => entry.id === item.id)
    if (!candidate || candidate.status !== 'queued') return
    if (item.cancelled) return void await setCandidate(queue, item, (current) => ({ ...current, status: 'cancelled', progress: null, error: item.reason ?? null }))
    const recipe = await compileCandidate(deps.weightroom(), experiment, candidate, false)
    // a LoRA merge applies to the engine's own model: the workflow loads it
    const parameters: Record<string, WorkflowValue> = { merge: recipe }
    if (candidate.recipe.kind === 'lora') parameters.model = (await deps.inference(await configFor(experiment, ''))).model.name ?? ''
    const output = await firstOutput(MERGE_WORKFLOW)
    await setCandidate(queue, item, (current) => ({ ...current, status: 'merging', error: null, progress: { stage: 'Starting', value: 0, max: 0 } }))
    const runs = runsOf(queue)
    const started = await runs.start({
      ownerId: item.owner, outputId: item.outputId, kind: 'compose', models: runModels(parameters),
      output: { name: output, as: 'files' },
      input: async () => ({ workflow: MERGE_WORKFLOW, parameters }),
      collect: async (outputs) => {
        const file = outputs[0]
        if (!file) throw new Error('The merge engine returned no report.')
        const key = file.filename.replace(/\.json$/, '')
        const report = await engineReport(queue.policies.studio.merge.worker, key)
        await setCandidate(queue, item, (current) => ({ ...current, status: 'ready', progress: null, error: null, report: report ?? current.report }))
      },
      fail: async (status, error) => {
        await setCandidate(queue, item, (current) => ({ ...current, status: status === 'error' ? 'failed' : 'cancelled', progress: null, error: error === null ? null : error.slice(0, queue.policies.validation.errorChars) })).catch(() => {})
      },
    })
    if (item.cancelled) await runs.cancel(item.owner)
    await started.finished
  }

  // ---- Test renders -----------------------------------------------------------------------

  /** One render's run: the experiment's engine on the column's model, with the column's recipe as `merge` for a candidate. */
  async function planRender(queue: MergeQueue, experiment: MergeExperiment, render: MergeRender) {
    const { policies } = queue
    let model: string
    let merge: string | null = null
    if (render.column.kind === 'candidate') {
      const columnId = render.column.id
      const candidate = experiment.candidates.find((entry) => entry.id === columnId)
      if (!candidate) throw new Error('The candidate this render is for is gone.')
      if (candidate.status === 'failed' || candidate.status === 'cancelled') throw new Error(`"${candidate.name}" did not merge${candidate.error ? `: ${candidate.error}` : '.'}`)
      const anchor = anchorSource(experiment, candidate.recipe)
      if (!anchor) throw new Error('The candidate has no model source to render with.')
      model = anchor.file
      merge = await compileCandidate(deps.weightroom(), experiment, candidate, false)
    } else {
      const columnId = render.column.id
      const source = experiment.sources.find((entry) => entry.id === columnId)
      if (!source) throw new Error('The source this render is for was removed.')
      model = source.file
    }
    const inference = await deps.inference(await configFor(experiment, model))
    const workflow = inference.definition.workflows.generate
    const declared = new Set(Object.keys((await deps.loadWorkflow(workflow)).parameters))
    const setup = experiment.tests.setup
    const size = setupSize(inference, { model: '', steps: setup.steps, size: setup.width && setup.height ? `${setup.width}x${setup.height}` : null, sampler: setup.sampler }, policies.images.dimensions)
    const negative = experiment.tests.prompts.find((entry) => entry.prompt === render.prompt)?.negative ?? ''
    const run = planGeneration(inference, { prompt: render.prompt, negative, ...size, seed: render.seed, ...setup.steps ? { steps: setup.steps } : {} })
    const parameters: Record<string, string | number | boolean> = {}
    for (const [name, value] of Object.entries(run.parameters)) {
      if (declared.has(name) && (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean')) parameters[name] = value
    }
    if (setup.sampler && declared.has('sampler')) parameters.sampler = setup.sampler
    if (setup.cfg !== null && declared.has('cfg')) parameters.cfg = setup.cfg
    if (merge) {
      if (!declared.has('merge')) throw new Error(`The ${inference.definition.label} workflow cannot run merged models yet.`)
      parameters.merge = merge
    }
    return { workflow, parameters, models: runModels(parameters), notes: recipeNotes(run.parameters) }
  }

  async function runRender(queue: MergeQueue, item: Item): Promise<void> {
    const { store } = queue
    const experiment = await experimentOf(queue, item.experimentId)
    const render = (await store.renders(item.experimentId)).find((entry) => entry.id === item.id)
    if (!render || render.status !== 'queued') return
    if (item.cancelled) return void await store.updateRender(item.experimentId, render.id, (current) => ({ ...current, status: 'cancelled', error: item.reason ?? null, finishedAt: Date.now() }))
    const planned = await planRender(queue, experiment, render)
    // the stored parameters are the run's, without the recipe (which is the candidate's, and large)
    const { merge: _merge, ...shown } = planned.parameters
    await store.updateRender(item.experimentId, render.id, (current) => ({ ...current, status: 'running', error: null, progress: { stage: 'Starting', value: 0, max: 0 }, parameters: { workflow: planned.workflow, ...shown } as MergeRenderParameters }))
    const runs = runsOf(queue)
    const started = await runs.start({
      ownerId: item.owner, outputId: item.outputId, kind: 'generate', models: planned.models,
      input: async () => ({ workflow: planned.workflow, parameters: { ...planned.parameters } }),
      complete: async (png, recorded) => {
        await store.writeImage(item.experimentId, render.id, png)
        const { merge: _recipe, ...kept } = recorded as MergeRenderParameters
        await store.updateRender(item.experimentId, render.id, (current) => ({ ...current, status: 'complete', error: null, progress: null, finishedAt: Date.now(), parameters: { ...current.parameters, ...kept, ...planned.notes } }))
      },
      fail: async (status, error) => {
        await store.updateRender(item.experimentId, render.id, (current) => current.status === 'complete' ? current : { ...current, status: status === 'error' ? 'failed' : 'cancelled', error, progress: null, finishedAt: Date.now() }).catch(() => {})
      },
    })
    if (item.cancelled) await runs.cancel(item.owner)
    await started.finished
  }

  // ---- Analysis ---------------------------------------------------------------------------

  async function runAnalyze(queue: MergeQueue, item: Item): Promise<void> {
    const experiment = await experimentOf(queue, item.experimentId)
    const analysis = (experiment.analyses ?? []).find((entry) => entry.id === item.id)
    if (!analysis || analysis.status !== 'queued') return
    if (item.cancelled) return void await setAnalysis(queue, item, (current) => ({ ...current, status: 'cancelled', progress: null, error: item.reason ?? null, finishedAt: Date.now() }))
    const parameters: Record<string, WorkflowValue> = { spec: await compileAnalysisSpec(deps.weightroom(), experiment, analysis, queue.policies.studio.merge.analysisSample) }
    const output = await firstOutput(ANALYZE_WORKFLOW)
    await setAnalysis(queue, item, (current) => ({ ...current, status: 'running', error: null, progress: { stage: 'Starting', value: 0, max: 0 } }))
    const runs = runsOf(queue)
    const started = await runs.start({
      // pinned like a merge: the result is read back from the merge worker's analysis route
      ownerId: item.owner, outputId: item.outputId, kind: 'compose', models: runModels(parameters), worker: queue.policies.studio.merge.worker,
      output: { name: output, as: 'files' },
      input: async () => ({ workflow: ANALYZE_WORKFLOW, parameters }),
      collect: async (outputs) => {
        const file = outputs[0]
        if (!file) throw new Error('The merge engine returned no analysis.')
        const key = file.filename.replace(/^analysis-/, '').replace(/\.json$/, '')
        const result = await analysisResult(queue.policies.studio.merge.worker, key)
        if (!result) throw new Error('The merge engine does not have the analysis result any more (it keeps the last 64). Run the analysis again.')
        await v2(queue.store).writeAnalysisResult(item.experimentId, item.id, result)
        await setAnalysis(queue, item, (current) => ({ ...current, status: 'complete', progress: null, error: null, key, finishedAt: Date.now() }))
      },
      fail: async (status, error) => {
        await setAnalysis(queue, item, (current) => ({
          ...current, status: status === 'error' ? 'failed' : 'cancelled', progress: null, finishedAt: Date.now(),
          error: error === null ? null : error.slice(0, queue.policies.validation.errorChars),
        })).catch(() => {})
      },
    })
    if (item.cancelled) await runs.cancel(item.owner)
    await started.finished
  }

  // ---- Save -------------------------------------------------------------------------------

  async function runSave(queue: MergeQueue, item: Item): Promise<void> {
    const save = item.save!
    if (item.cancelled) return save.reject(new Error(item.reason ?? 'The save was stopped.'))
    const experiment = await experimentOf(queue, item.experimentId)
    const candidate = experiment.candidates.find((entry) => entry.id === item.id)
    if (!candidate) throw new Error('This candidate no longer exists.')
    const parameters: Record<string, WorkflowValue> = {
      merge: await compileCandidate(deps.weightroom(), experiment, candidate, true), stem: save.spec.stem, parts: save.spec.parts, metadata: save.spec.metadata,
    }
    if (candidate.recipe.kind === 'lora') parameters.model = (await deps.inference(await configFor(experiment, ''))).model.name ?? ''
    save.spec.previews.slice(0, 4).forEach((preview, index) => { parameters[`preview_${index + 1}`] = { name: preview.name, bytes: preview.bytes } satisfies WorkflowImage })
    const output = await firstOutput(SAVE_WORKFLOW)
    const runs = runsOf(queue)
    const started = await runs.start({
      ownerId: item.owner, outputId: item.outputId, kind: 'compose', models: runModels(parameters),
      output: { name: output, as: 'files', many: true },
      input: async () => ({ workflow: SAVE_WORKFLOW, parameters }),
      collect: async (outputs) => {
        if (!outputs.length) throw new Error('The save wrote no files.')
        save.resolve({ files: outputs.map((file) => ({ filename: file.filename, subfolder: file.subfolder })) })
      },
      fail: async (status, error) => { save.reject(new Error(error ?? (status === 'cancelled' ? 'The save was stopped.' : 'The save failed.'))) },
    })
    if (item.cancelled) await runs.cancel(item.owner)
    await started.finished
  }

  /** Runs one item to its end. Never throws: whatever goes wrong is that item's failure. */
  async function run(queue: MergeQueue, item: Item): Promise<void> {
    try {
      if (item.kind === 'merge') await runMerge(queue, item)
      else if (item.kind === 'render') await runRender(queue, item)
      else if (item.kind === 'analyze') await runAnalyze(queue, item)
      else await runSave(queue, item)
    } catch (error) {
      const text = describe(error, queue.policies)
      if (item.kind === 'merge') await setCandidate(queue, item, (current) => ({ ...current, status: 'failed', progress: null, error: text })).catch(() => {})
      else if (item.kind === 'render') await queue.store.updateRender(item.experimentId, item.id, (current) => ({ ...current, status: 'failed', error: text, progress: null, finishedAt: Date.now() })).catch(() => {})
      else if (item.kind === 'analyze') await setAnalysis(queue, item, (current) => ({ ...current, status: 'failed', progress: null, error: text, finishedAt: Date.now() })).catch(() => {})
      else item.save?.reject(new Error(text))
    }
  }

  function pump(queue: MergeQueue): void {
    while (queue.running.size < 1 && queue.waiting.length) {
      const item = queue.waiting.shift()!
      queue.running.set(item.owner, item)
      notify(item.experimentId, item.kind, item.id)
      void run(queue, item).finally(() => {
        queue.running.delete(item.owner)
        pump(queue)
        settle(queue)
        notify(item.experimentId, item.kind, item.id)
      })
    }
  }

  function wait(queue: MergeQueue, item: Item): void {
    if (queue.running.has(item.owner) || queue.waiting.some((other) => other.owner === item.owner)) return
    queue.waiting.push(item)
    notify(item.experimentId, item.kind, item.id)
    pump(queue)
  }

  const item = (kind: MergeItemKind, experimentId: string, id: string): Item =>
    ({ kind, experimentId, id, owner: kind === 'save' ? `save.${id}` : id, outputId: attempt(kind), cancelled: false, lastWrite: 0 })

  async function stateOf(queue: MergeQueue, experimentId: string): Promise<MergeQueueStateV2> {
    const runs = runsOf(queue)
    return {
      queued: queue.waiting.filter(onExperiment(experimentId)).length,
      running: [...queue.running.values()].filter(onExperiment(experimentId)).map((entry) => ({ kind: entry.kind, id: entry.id, ownerId: entry.owner, job: runs.get(entry.owner) })),
    }
  }

  /** Stops queued items (their documents record it) and live runs. */
  async function stop(queue: MergeQueue, entries: Item[], reason: string | null): Promise<void> {
    const runs = runsOf(queue)
    await Promise.all(entries.map(async (entry) => {
      if (queue.running.has(entry.owner)) { entry.cancelled = true; entry.reason = reason; await runs.cancel(entry.owner); return }
      queue.waiting = queue.waiting.filter((other) => other !== entry)
      if (entry.kind === 'merge') await setCandidate(queue, entry, (current) => ({ ...current, status: 'cancelled', progress: null, error: reason })).catch(() => {})
      else if (entry.kind === 'render') await queue.store.updateRender(entry.experimentId, entry.id, (current) => ({ ...current, status: 'cancelled', error: reason, finishedAt: Date.now() })).catch(() => {})
      else if (entry.kind === 'analyze') await setAnalysis(queue, entry, (current) => ({ ...current, status: 'cancelled', progress: null, error: reason, finishedAt: Date.now() })).catch(() => {})
      else entry.save?.reject(new Error(reason ?? 'The save was stopped.'))
      notify(entry.experimentId, entry.kind, entry.id)
    }))
    settle(queue)
  }

  return {
    async mergeCandidate(experimentId: string, candidateId: string) {
      wait(await queueOf(), item('merge', experimentId, candidateId))
    },
    async analyze(experimentId: string, analysisId: string) {
      wait(await queueOf(), item('analyze', experimentId, analysisId))
    },
    watch(experimentId: string, listener: (change: MergeWatchChange) => void): () => void {
      const set = listeners.get(experimentId) ?? new Set<(change: MergeWatchChange) => void>()
      listeners.set(experimentId, set)
      set.add(listener)
      return () => {
        set.delete(listener)
        if (!set.size && listeners.get(experimentId) === set) listeners.delete(experimentId)
      }
    },
    async exportWorkflow(experimentId: string, candidateId: string): Promise<string> {
      const queue = await queueOf()
      const experiment = await experimentOf(queue, experimentId)
      if (!experiment.candidates.some((entry) => entry.id === candidateId)) throw new Error('This candidate no longer exists.')
      const prompt = experiment.tests.prompts[0]
      const render: MergeRender = {
        id: 'export', column: { kind: 'candidate', id: candidateId }, prompt: prompt?.prompt ?? 'a test picture', seed: prompt?.seed ?? 0, status: 'queued', error: null,
        progress: null, createdAt: Date.now(), finishedAt: null, score: null, note: null, parameters: null,
      }
      const planned = await planRender(queue, experiment, render)
      const definition = await deps.loadWorkflow(planned.workflow)
      return JSON.stringify(resolveGraph(definition, resolveParameters(definition, planned.parameters, deps.seed) as Parameters<typeof resolveGraph>[1]), null, 2)
    },
    async renderQueued(experimentId: string, renderIds: readonly string[]) {
      const queue = await queueOf()
      for (const id of renderIds) wait(queue, item('render', experimentId, id))
    },
    async save(experimentId: string, candidateId: string, spec: MergeSaveSpec): Promise<MergeSaved> {
      const queue = await queueOf()
      return await new Promise<MergeSaved>((resolve, reject) => {
        wait(queue, { ...item('save', experimentId, candidateId), save: { spec, resolve, reject } })
      })
    },
    async cancel(experimentId: string, target?: { candidate?: string; render?: string; analysis?: string }): Promise<number> {
      const queue = await queueOf()
      const matches = (entry: Item) => entry.experimentId === experimentId
        && (!target
          || (target.candidate !== undefined && entry.id === target.candidate && entry.kind === 'merge')
          || (target.render !== undefined && entry.id === target.render && entry.kind === 'render')
          || (target.analysis !== undefined && entry.id === target.analysis && entry.kind === 'analyze'))
      const entries = [...queue.waiting, ...queue.running.values()].filter(matches)
      await stop(queue, entries, null)
      return entries.length
    },
    async resume(experimentId: string): Promise<void> {
      const queue = await queueOf()
      const experiment = await queue.store.experiment(experimentId)
      if (!experiment) return
      const live = (id: string) => queue.running.has(id) || queue.waiting.some((entry) => entry.owner === id)
      // left merging or running by a process that ended: no run is live for it, so it goes back to the queue
      for (const candidate of experiment.candidates) {
        if (live(candidate.id) || (candidate.status !== 'queued' && candidate.status !== 'merging')) continue
        if (candidate.status === 'merging') await setCandidate(queue, { experimentId, id: candidate.id } as Item, (current) => ({ ...current, status: 'queued', progress: null }))
        wait(queue, item('merge', experimentId, candidate.id))
      }
      for (const analysis of experiment.analyses ?? []) {
        if (live(analysis.id) || (analysis.status !== 'queued' && analysis.status !== 'running')) continue
        if (analysis.status === 'running') await setAnalysis(queue, { experimentId, id: analysis.id }, (current) => ({ ...current, status: 'queued', progress: null }))
        wait(queue, item('analyze', experimentId, analysis.id))
      }
      for (const render of await queue.store.renders(experimentId)) {
        if (live(render.id) || (render.status !== 'queued' && render.status !== 'running')) continue
        if (render.status === 'running') await queue.store.updateRender(experimentId, render.id, (current) => ({ ...current, status: 'queued', progress: null }))
        wait(queue, item('render', experimentId, render.id))
      }
      pump(queue)
    },
    async state(experimentId: string): Promise<MergeQueueStateV2> {
      return await stateOf(await queueOf(), experimentId)
    },
    async idle(experimentId: string, ms: number, signal?: AbortSignal): Promise<MergeQueueStateV2> {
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
    list(): readonly ImageJob[] {
      return [...registry.values()].map((active) => structuredClone(active.job))
    },
    /** The workspace closed or locked: runs stop; queued merges and renders stay queued in their documents until the experiment opens again. A save is never stopped. */
    async cancelAll(reason = 'The workspace closed.', workspaceId?: string): Promise<void> {
      const stopped = [...queues.values()].filter((queue) => workspaceId === undefined || queue.id === workspaceId)
      for (const queue of stopped) {
        const dropped = queue.waiting.filter((entry) => entry.kind !== 'save')
        queue.waiting = queue.waiting.filter((entry) => entry.kind === 'save')
        for (const entry of dropped) notify(entry.experimentId, entry.kind, entry.id)
        for (const entry of queue.running.values()) if (entry.kind !== 'save') Object.assign(entry, { cancelled: true, reason })
      }
      await Promise.all(stopped.map((queue) => runsOf(queue).cancelAll(reason, queue.id, (active) => active.job.ownerId.startsWith('save.'))))
      for (const queue of stopped) settle(queue)
    },
    /** The NSFW setting turned off: stop this workspace's runs on now-hidden models. A save is never stopped. */
    async cancelBlocked(workspaceId: string, blocked: Parameters<ReturnType<typeof createImageRuns>['cancelBlocked']>[1]): Promise<void> {
      const queue = queues.get(workspaceId)
      if (queue) await runsOf(queue).cancelBlocked(workspaceId, blocked, (active) => active.job.ownerId.startsWith('save.'))
    },
  } satisfies MergeJobsV2 & { cancelBlocked: unknown }
}

export const mergeJobs = createMergeJobs(
  {
    ...defaultImageRunDeps, store: mergeStore, weightroom,
    inference: async (config) => (await import('~/server/image-inference/active')).resolveActiveImageInference(config, await agentDocStore.load()),
  },
  processSingleton('model-studio.merge.queue', () => new Map<string, MergeQueue>()),
  processSingleton('model-studio.merge.imageRuns', () => new Map()),
  processSingleton('model-studio.merge.listeners', () => new Map()),
)

// Runs write into the open workspace: stop them before it changes or locks.
beforeWorkspaceChange((storeId) => mergeJobs.cancelAll('The workspace closed.', storeId))

// The workspace turned NSFW off: stop its runs on now-hidden models.
modelPolicyEnforcer.onBlocked('model-studio-merge', (workspaceId, blocked) => mergeJobs.cancelBlocked(workspaceId, blocked))
