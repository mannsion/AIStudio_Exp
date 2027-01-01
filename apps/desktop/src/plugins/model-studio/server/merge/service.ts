import { uuidv7 } from '~/lib/ids'
import { modelDocsFor } from '~/server/image-inference/model-docs'
import { readPolicies } from '~/server/policies/store'
import { weightroom } from '~/server/weightroom/client'
import type {
  ComponentRecipe, MergeAnalysis, MergeAnalysisResult, MergeAnalysisSpec, MergeArchitectureId, MergeCandidate, MergeCandidateOrigin, MergeComponent, MergeExperiment, MergeInput, MergeLibrary,
  MergePreset, MergePresetLibrary, MergeRecipe, MergeRender, MergeResidency, MergeSaveForm, MergeSweepSpec, MergeTestColumn, MergeTestPrompt, MergeTestSetup, MergeWeights,
} from '../../contracts/merge'
import { architectureView, discoverBlocks } from '../../domain/merge/architectures'
import { recipeExport, parseRecipeImport } from '../../domain/merge/exchange'
import { emptyWeights } from '../../domain/merge/matrix'
import { MERGE_METHODS } from '../../domain/merge/methods'
import { defaultRecipe, recipeSummary, sweepRecipes, validateRecipe } from '../../domain/merge/recipe'
import type { MergeBackend } from '../context'
import { engineDrop, residencyOf } from './engine-client'
import { anchorSource, jobsV2, mergeJobs, type MergeQueueStateV2 } from './jobs'
import { saveMergeCandidate } from './register'
import { mergeStore, v2 } from './store'
import {
  analysis, architectureOfFamily, buildSource, componentOf, findLibrarySource, libraryIndex, mergeInfoBySource, mergeInfoOf, sourceOptions, sourceProblem, tensorListings, tensorsOf,
  type SourceFeeds, type SourceOption, type TensorEntry,
} from './sources'

/**
 * The functions behind Merge Exp's API (client/merge/api.ts) and the Merge agent's tools (agent/tools.ts), so both share
 * one implementation. Each takes the plugin's merge backend (`modelStudioBackend(services).merge`, or `mergeBackend` for
 * the API) and the same object the API function takes as its data. Plain-English errors: they are shown to the user and
 * read by the agent.
 */

/** The image engine each architecture's test renders run on (the engine ids of the app's catalog); `generic` has none. */
const ENGINE_OF: Record<MergeArchitectureId, string | null> = { krea2: 'krea2', 'qwen-image-2.1': 'qwen-image', flux1: 'flux1-dev', 'flux3-klein': 'flux3-klein', sdxl: 'sdxl', generic: null }

const COMPONENTS = { model: 'model', textEncoder: 'text_encoder', vae: 'vae' } as const
type RecipeComponent = keyof typeof COMPONENTS

const policiesOf = async () => (await readPolicies()).studio.merge
const clientOf = () => weightroom()

const requireExperiment = async (merge: MergeBackend, id: string): Promise<MergeExperiment> => {
  const experiment = await merge.store.experiment(id)
  if (!experiment) throw new Error('This experiment no longer exists.')
  return experiment
}

const candidateOf = (experiment: MergeExperiment, id: string): MergeCandidate => {
  const candidate = experiment.candidates.find((item) => item.id === id)
  if (!candidate) throw new Error('This candidate no longer exists.')
  return candidate
}

const tagOf = (experimentId: string, candidateId: string) => `${experimentId}/${candidateId}`

/** The experiment's architecture view for a component (blocks as discovered from the base source). */
const viewOf = (experiment: MergeExperiment, component: MergeComponent) => {
  if (!experiment.architecture) throw new Error('Add a model source first: the architecture comes from it.')
  return architectureView(experiment.architecture, component, experiment.blocks[component] ?? [])
}

// ---- Readers ------------------------------------------------------------------------------

export const mergeLibrary = (merge: MergeBackend): Promise<MergeLibrary> => merge.store.library()

export async function mergeResidency(merge: MergeBackend): Promise<MergeResidency> {
  void merge
  return await residencyOf((await policiesOf()).worker)
}

/** What the page can wait for from the library without holding its experiment back (the headers are cached once read). */
const soon = <T>(work: Promise<T>, ms = 3000): Promise<T | undefined> => {
  let timer: ReturnType<typeof setTimeout> | undefined
  return Promise.race([work.catch(() => undefined), new Promise<undefined>((resolve) => { timer = setTimeout(resolve, ms) as unknown as typeof timer })]).finally(() => clearTimeout(timer))
}

export type ExperimentView = {
  experiment: MergeExperiment; renders: MergeRender[]; residency: MergeResidency; queue: MergeQueueStateV2
  /** The layout source's logical tensors per component, and what each source file's own metadata says about its merge (per letter); left out while the library cannot be read. */
  tensors?: Partial<Record<MergeComponent, TensorEntry[]>>
  mergeInfo?: Record<string, string | null>
}

/** An experiment with its renders and the engine's RAM; renders and merges a restart left waiting are picked up first. */
export async function experimentView(merge: MergeBackend, input: { id: string }): Promise<ExperimentView> {
  await merge.jobs.resume(input.id)
  // plots and optimizer runs a restart left `running` read as stopped (runs.ts keeps the live ones in memory)
  await (await import('./runs')).reconcileRuns(merge, input).catch(() => {})
  const experiment = await requireExperiment(merge, input.id)
  const client = clientOf()
  const [renders, residency, queue, tensors, mergeInfo] = await Promise.all([
    merge.store.renders(input.id), mergeResidency(merge), jobsV2(merge.jobs).state(input.id),
    soon(tensorListings(client, experiment)), soon(mergeInfoBySource(client, experiment.sources)),
  ])
  return { experiment, renders, residency, queue, ...tensors ? { tensors } : {}, ...mergeInfo ? { mergeInfo } : {} }
}

export async function listSourceOptions(merge: MergeBackend, input: { id: string; feeds: SourceFeeds; query?: string }): Promise<{ options: SourceOption[] }> {
  const [experiment, policy] = await Promise.all([requireExperiment(merge, input.id), readPolicies()])
  return { options: await sourceOptions(clientOf(), experiment, input.feeds, input.query, policy.models.listLimit) }
}

// ---- Experiments --------------------------------------------------------------------------

/** A new experiment, pinned to an engine when `architecture` is given (only that engine's models can join it), else to the first model's. */
export const createExperiment = (merge: MergeBackend, input: { name: string; mergeKind: MergeExperiment['mergeKind']; architecture?: MergeArchitectureId | null }) =>
  merge.store.createExperiment({ ...input, engine: input.architecture ? ENGINE_OF[input.architecture] : null })

export async function renameExperiment(merge: MergeBackend, input: { id: string; name: string }) {
  const name = input.name.trim()
  if (!name) throw new Error('Name the experiment first.')
  return await merge.store.updateExperiment(input.id, (experiment) => ({ ...experiment, name }))
}

export const setCurrentExperiment = (merge: MergeBackend, input: { id: string | null }) => merge.store.setCurrent(input.id)

/** Stops the experiment's work, frees its candidates from the engine's RAM and removes everything (the caller stops its agent first). */
export async function deleteExperiment(merge: MergeBackend, input: { id: string }) {
  const experiment = await merge.store.experiment(input.id)
  await merge.jobs.cancel(input.id)
  if (experiment?.candidates.length) await engineDrop((await policiesOf()).worker, { tags: experiment.candidates.map((candidate) => tagOf(input.id, candidate.id)) })
  await merge.store.deleteExperiment(input.id)
  return { ok: true as const }
}

export const setView = (merge: MergeBackend, input: { id: string; view: MergeExperiment['view'] }) =>
  merge.store.updateExperiment(input.id, (experiment) => ({ ...experiment, view: input.view }))

/** The agent's status card: the goal and its checklist (null clears it). */
export const setStatus = (merge: MergeBackend, input: { id: string; status: MergeExperiment['status'] }) =>
  merge.store.updateExperiment(input.id, (experiment) => ({ ...experiment, status: input.status }))

// ---- Sources and recipe -------------------------------------------------------------------

/** The recipe with a newly added source wired in the obvious place (the user and the agent refine it from there). */
function wired(experiment: MergeExperiment, recipe: MergeRecipe, source: MergeExperiment['sources'][number]): MergeRecipe {
  if (source.feeds === 'lora') {
    const limit = 8
    return recipe.loras.length >= limit ? recipe : { ...recipe, loras: [...recipe.loras, { source: source.id, strength: 1, clipStrength: 1, weights: null }] }
  }
  const key: RecipeComponent = source.feeds === 'model' ? 'model' : source.feeds === 'text_encoder' ? 'textEncoder' : 'vae'
  const current = recipe[key]
  if (current.mode === 'merge') {
    const spec = MERGE_METHODS[current.method]
    return current.inputs.length < spec.inputs.max ? { ...recipe, [key]: { ...current, inputs: [...current.inputs, { source: source.id, weight: 1 }] } } : recipe
  }
  if (key === 'model' || current.mode === 'graph') return recipe
  if (current.mode === 'engine') return { ...recipe, [key]: { mode: 'keep', source: source.id } }
  // a second text encoder or VAE: the two are blended halfway until told otherwise
  const view = architectureView(recipe.architecture, COMPONENTS[key], experiment.blocks[COMPONENTS[key]] ?? [])
  const merged: ComponentRecipe = {
    mode: 'merge', method: 'weighted_sum', base: current.source, inputs: [{ source: source.id, weight: 1 }], params: {}, weights: emptyWeights(view, 0.5),
  }
  return { ...recipe, [key]: merged }
}

/** Adds a Weightroom model as the next lettered source. The first model source fixes the architecture, the engine and the blocks. */
export async function addSource(merge: MergeBackend, input: { id: string; record: string; feeds: SourceFeeds }) {
  const [experiment, policy, client] = await Promise.all([requireExperiment(merge, input.id), policiesOf(), Promise.resolve(clientOf())])
  if (experiment.sources.length >= policy.sourcesMax) throw new Error(`An experiment holds at most ${policy.sourcesMax} sources.`)
  if (experiment.sources.some((source) => source.record === input.record)) throw new Error('That model is already a source of this experiment.')
  if (experiment.mergeKind === 'lora' && input.feeds !== 'lora') throw new Error('A LoRA merge takes LoRAs only; the engine supplies the model.')
  const draft = await buildSource(client, input.record, input.feeds)
  const problem = await sourceProblem(client, experiment, draft)
  if (problem) throw new Error(problem)
  const taxonomy = await client.taxonomy()
  const architecture = experiment.architecture ?? architectureOfFamily(taxonomy, draft.family)
  if (experiment.sources.length === 0 && input.feeds !== 'model' && experiment.mergeKind === 'model') throw new Error('Add the model to merge first: text encoders, VAEs and LoRAs come after it.')
  const component = componentOf(input.feeds)
  const found = component && !experiment.blocks[component] ? discoverBlocks(architecture, component, (await analysis(client, draft)).names) : null
  return await merge.store.updateExperiment(input.id, (current) => {
    const source = { ...draft, id: String.fromCharCode(65 + current.nextSource) }
    const sources = [...current.sources, source]
    const next: MergeExperiment = {
      ...current, architecture, engine: current.engine ?? ENGINE_OF[architecture], sources, nextSource: current.nextSource + 1,
      blocks: component && found ? { ...current.blocks, [component]: found } : current.blocks,
    }
    if (!next.recipe) next.recipe = defaultRecipe(next.mergeKind, architecture, sources, viewOf(next, 'model'))
    else next.recipe = wired(next, next.recipe, source)
    return next
  })
}

/**
 * Puts another Weightroom model behind a source's letter (A stays A): every merge step and component that reads the letter
 * keeps reading it, the board keeps its column, and the pictures the old model drew are deleted. The new model is held to the
 * experiment's engine and to the other sources' tensors, as an added one is; the candidates already made keep their recipes.
 */
export async function replaceSource(merge: MergeBackend, input: { id: string; source: string; record: string }) {
  const [experiment, client] = await Promise.all([requireExperiment(merge, input.id), Promise.resolve(clientOf())])
  const old = experiment.sources.find((source) => source.id === input.source)
  if (!old) throw new Error('That source is not in this experiment.')
  if (old.record === input.record) return experiment
  if (experiment.sources.some((source) => source.record === input.record)) throw new Error('That model is already a source of this experiment.')
  const draft = await buildSource(client, input.record, old.feeds)
  const problem = await sourceProblem(client, { ...experiment, sources: experiment.sources.filter((source) => source.id !== input.source) }, draft)
  if (problem) throw new Error(problem)
  const stale = (await merge.store.renders(input.id)).filter((render) => render.column.kind === 'source' && render.column.id === input.source).map((render) => render.id)
  if (stale.length) await deleteRenders(merge, { id: input.id, renders: stale })
  return await merge.store.updateExperiment(input.id, (current) => ({
    ...current, sources: current.sources.map((source) => (source.id === input.source ? { ...draft, id: source.id } : source)),
  }))
}

/** Removes a source and every place the recipe used it (the candidates already made keep their recipes). */
export async function removeSource(merge: MergeBackend, input: { id: string; source: string }) {
  return await merge.store.updateExperiment(input.id, (experiment) => {
    const removed = experiment.sources.find((source) => source.id === input.source)
    if (!removed) throw new Error('That source is not in this experiment.')
    const sources = experiment.sources.filter((source) => source.id !== input.source)
    if (!sources.length) return { ...experiment, sources, architecture: null, engine: null, blocks: {}, recipe: null }
    const recipe = experiment.recipe
    if (!recipe) return { ...experiment, sources }
    const strip = (component: ComponentRecipe): ComponentRecipe => {
      if (component.mode === 'keep') return component.source === input.source ? { mode: 'engine' } : component
      if (component.mode === 'graph') {
        return { ...component, nodes: component.nodes.map((node) => ({ ...node, base: node.base === input.source ? null : node.base, inputs: node.inputs.filter((item) => item.ref !== input.source) })) }
      }
      if (component.mode !== 'merge') return component
      const inputs = component.inputs.filter((item) => item.source !== input.source)
      const base = component.base === input.source ? (inputs[0]?.source ?? null) : component.base
      return { ...component, base, inputs: base && inputs[0]?.source === base ? inputs.slice(1) : inputs }
    }
    return {
      ...experiment, sources,
      recipe: { ...recipe, model: strip(recipe.model), textEncoder: strip(recipe.textEncoder), vae: strip(recipe.vae), loras: recipe.loras.filter((lora) => lora.source !== input.source) },
    }
  })
}

/** Replaces the experiment's working recipe (the page's debounced edit, the agent's `set_*` tools). */
export async function updateRecipe(merge: MergeBackend, input: { id: string; recipe: MergeRecipe }) {
  return await merge.store.updateExperiment(input.id, (experiment) => {
    if (experiment.architecture && input.recipe.architecture !== experiment.architecture) throw new Error(`This experiment is ${experiment.architecture}; the recipe says ${input.recipe.architecture}.`)
    if (input.recipe.kind !== experiment.mergeKind) throw new Error(`This experiment merges ${experiment.mergeKind}s; the recipe says ${input.recipe.kind}.`)
    return { ...experiment, recipe: input.recipe }
  })
}

/** Sets which sources a component's merge reads and their weights (and its base, for methods that measure against one). */
export async function setInputs(merge: MergeBackend, input: { id: string; component: RecipeComponent; base?: string | null; inputs: MergeInput[] }) {
  return await merge.store.updateExperiment(input.id, (experiment) => {
    const recipe = experiment.recipe
    if (!recipe) throw new Error('Add a source first: the recipe starts with it.')
    const component = recipe[input.component]
    if (component.mode !== 'merge') throw new Error(`The ${input.component} is not merged (it is ${component.mode}); set it to merge first.`)
    for (const item of [...input.inputs, ...input.base ? [{ source: input.base }] : []]) {
      if (!experiment.sources.some((source) => source.id === item.source)) throw new Error(`There is no source ${item.source} in this experiment.`)
    }
    const max = MERGE_METHODS[component.method].inputs.max
    if (input.inputs.length > max) throw new Error(`${MERGE_METHODS[component.method].label} takes at most ${max} inputs.`)
    return { ...experiment, recipe: { ...recipe, [input.component]: { ...component, base: input.base === undefined ? component.base : input.base, inputs: input.inputs } } }
  })
}

// ---- Candidates ---------------------------------------------------------------------------

const nextName = (experiment: MergeExperiment) => `v${1 + Math.max(0, ...experiment.candidates.map((candidate) => Number(/^v(\d+)$/.exec(candidate.name)?.[1] ?? 0)))}`

function newCandidate(recipe: MergeRecipe, name: string, sweep: MergeCandidate['sweep'], lineage: { parent: string | null; origin: MergeCandidateOrigin }): MergeCandidate {
  return { id: uuidv7(), name, recipe: structuredClone(recipe), createdAt: Date.now(), status: 'queued', progress: null, error: null, report: null, saved: null, sweep, note: '', ...lineage, score: null }
}

/** The candidate a new one descends from when the caller does not say: the one the page has selected (the last made, or the one forked from). */
const defaultParent = (experiment: MergeExperiment): string | null =>
  experiment.view.candidate && experiment.candidates.some((candidate) => candidate.id === experiment.view.candidate) ? experiment.view.candidate : null

/** Adds the candidates and queues their merges; `select` (the default) makes the last one the page's selected candidate. */
async function queueCandidates(merge: MergeBackend, experimentId: string, made: MergeCandidate[], select = true): Promise<void> {
  const policy = await policiesOf()
  await merge.store.updateExperiment(experimentId, (experiment) => {
    if (experiment.candidates.length + made.length > policy.candidatesMax) throw new Error(`An experiment holds at most ${policy.candidatesMax} candidates. Delete some first.`)
    return { ...experiment, candidates: [...experiment.candidates, ...made], view: { ...experiment.view, candidate: select ? made.at(-1)?.id ?? experiment.view.candidate : experiment.view.candidate } }
  })
  for (const candidate of made) await merge.jobs.mergeCandidate(experimentId, candidate.id)
}

function checkRecipe(experiment: MergeExperiment, recipe: MergeRecipe | null): MergeRecipe {
  if (!recipe) throw new Error('There is no recipe yet: add a model source first.')
  const problems = validateRecipe(experiment, recipe)
  if (problems.length) throw new Error(`The recipe is not ready: ${problems.join(' ')}`)
  return recipe
}

/**
 * Merges the working recipe (or `recipe`, a plot's cell or an optimizer's trial) into a new candidate (queued; it merges in the
 * engine's RAM and stays there until dropped). `parent` is the candidate it descends from (default: the page's selected one;
 * null: none) and `origin` what made it; `select: false` leaves the page's selection where it was.
 */
export async function mergeCandidate(
  merge: MergeBackend, input: { id: string; name?: string; parent?: string | null; origin?: MergeCandidateOrigin; recipe?: MergeRecipe; select?: boolean },
): Promise<MergeCandidate> {
  const experiment = await requireExperiment(merge, input.id)
  const parent = input.parent === undefined ? defaultParent(experiment) : input.parent
  if (parent !== null) candidateOf(experiment, parent)
  const candidate = newCandidate(checkRecipe(experiment, input.recipe ?? experiment.recipe), input.name?.trim() || nextName(experiment), null, { parent, origin: input.origin ?? 'manual' })
  await queueCandidates(merge, input.id, [candidate], input.select ?? true)
  if ((input.origin ?? 'manual') === 'manual') await showOnBoard(merge, input.id, candidate.id)
  return candidate
}

/** A merge made by hand (or by the agent) joins the picture board, beside the model sources when the board has none of them. */
async function showOnBoard(merge: MergeBackend, id: string, candidate: string) {
  await merge.store.updateExperiment(id, (current) => {
    const columns = [...current.tests.columns]
    if (!columns.some((column) => column.kind === 'source')) for (const source of current.sources) if (source.feeds === 'model') columns.push({ kind: 'source', id: source.id })
    if (!columns.some((column) => column.kind === 'candidate' && column.id === candidate)) columns.push({ kind: 'candidate', id: candidate })
    return { ...current, tests: { ...current.tests, columns } }
  })
}

/** One candidate per value of the sweep (at most `sweepMax`), optionally rendering the experiment's test prompts on each. */
export async function sweep(merge: MergeBackend, input: { id: string; sweep: MergeSweepSpec; render: boolean }): Promise<MergeCandidate[]> {
  const [experiment, policy] = await Promise.all([requireExperiment(merge, input.id), policiesOf()])
  const recipe = checkRecipe(experiment, experiment.recipe)
  const variants = sweepRecipes(recipe, input.sweep, viewOf(experiment, 'model'))
  if (!variants.length) throw new Error('The sweep has no values.')
  if (variants.length > policy.sweepMax) throw new Error(`A sweep makes at most ${policy.sweepMax} candidates; this one makes ${variants.length}.`)
  const group = uuidv7()
  const parent = defaultParent(experiment)
  let name = nextName(experiment)
  const made = variants.map((variant) => {
    const candidate = newCandidate(variant.recipe, name, { id: group, label: variant.label }, { parent, origin: 'sweep' })
    name = `v${Number(name.slice(1)) + 1}`
    return candidate
  })
  await queueCandidates(merge, input.id, made)
  if (input.render) {
    const current = await requireExperiment(merge, input.id)
    await renderTests(merge, { id: input.id, columns: made.map((candidate): MergeTestColumn => ({ kind: 'candidate', id: candidate.id })), prompts: current.tests.prompts.map((prompt) => prompt.id) })
  }
  return made
}

export const renameCandidate = (merge: MergeBackend, input: { id: string; candidate: string; name: string }) =>
  merge.store.updateExperiment(input.id, (experiment) => {
    const name = input.name.trim()
    if (!name) throw new Error('Name the candidate first.')
    candidateOf(experiment, input.candidate)
    return { ...experiment, candidates: experiment.candidates.map((candidate) => candidate.id === input.candidate ? { ...candidate, name } : candidate) }
  })

/** Frees candidates from the engine's RAM (they merge again from their recipes when used); `all` frees every candidate of the engine. */
export async function dropCandidates(merge: MergeBackend, input: { id: string; candidates?: string[]; all?: boolean }): Promise<{ dropped: number; freed: number }> {
  const experiment = await requireExperiment(merge, input.id)
  const worker = (await policiesOf()).worker
  const tags = (input.candidates ?? experiment.candidates.map((candidate) => candidate.id)).map((candidate) => tagOf(input.id, candidate))
  const answer = await engineDrop(worker, input.all ? { all: true } : { tags })
  return answer ?? { dropped: 0, freed: 0 }
}

/** Removes a candidate: its work stops, its RAM is freed and its test renders go. */
export async function deleteCandidate(merge: MergeBackend, input: { id: string; candidate: string }) {
  const experiment = await requireExperiment(merge, input.id)
  const removed = candidateOf(experiment, input.candidate)
  await merge.jobs.cancel(input.id, { candidate: input.candidate })
  const renders = (await merge.store.renders(input.id)).filter((render) => render.column.kind === 'candidate' && render.column.id === input.candidate)
  for (const render of renders) await merge.jobs.cancel(input.id, { render: render.id })
  await merge.store.deleteRenders(input.id, renders.map((render) => render.id))
  await engineDrop((await policiesOf()).worker, { tags: [tagOf(input.id, input.candidate)] })
  return await merge.store.updateExperiment(input.id, (current) => ({
    // its descendants move up to its own parent, so the lineage stays whole
    ...current, candidates: current.candidates.filter((candidate) => candidate.id !== input.candidate)
      .map((candidate) => candidate.parent === input.candidate ? { ...candidate, parent: removed.parent ?? null } : candidate),
    tests: { ...current.tests, columns: current.tests.columns.filter((column) => !(column.kind === 'candidate' && column.id === input.candidate)) },
    view: {
      candidate: current.view.candidate === input.candidate ? null : current.view.candidate,
      compare: current.view.compare && current.view.compare.includes(input.candidate) ? null : current.view.compare,
    },
  }))
}

// ---- Tests --------------------------------------------------------------------------------

export async function setTests(merge: MergeBackend, input: { id: string; prompts: MergeTestPrompt[]; setup: MergeTestSetup; columns: MergeTestColumn[] }) {
  const policy = await policiesOf()
  if (input.prompts.length > policy.promptsMax) throw new Error(`An experiment holds at most ${policy.promptsMax} test prompts.`)
  return await merge.store.updateExperiment(input.id, (experiment) => {
    for (const column of input.columns) {
      const exists = column.kind === 'candidate' ? experiment.candidates.some((candidate) => candidate.id === column.id) : experiment.sources.some((source) => source.id === column.id)
      if (!exists) throw new Error(`A test column names a ${column.kind} that is not in this experiment.`)
    }
    return { ...experiment, tests: { prompts: input.prompts, setup: input.setup, columns: input.columns } }
  })
}

/**
 * Queues renders for each column x prompt that has none yet (a render still waiting, running or finished for the same
 * column, prompt and seed is not made again). `prompts` are prompt ids (or prompts) of the experiment; both default to all
 * of the experiment's.
 */
export async function renderTests(merge: MergeBackend, input: { id: string; columns?: MergeTestColumn[]; prompts?: (string | MergeTestPrompt)[] }): Promise<{ renders: MergeRender[]; skipped: number }> {
  const experiment = await requireExperiment(merge, input.id)
  if (!experiment.engine) throw new Error('Add a model source first: test renders run on its engine.')
  const columns = input.columns ?? experiment.tests.columns
  const wanted = input.prompts ?? experiment.tests.prompts.map((prompt) => prompt.id)
  const prompts = wanted.map((item) => typeof item === 'string' ? experiment.tests.prompts.find((prompt) => prompt.id === item) : item)
  if (prompts.some((prompt) => !prompt)) throw new Error('A prompt to render is no longer in this experiment.')
  if (!columns.length) throw new Error('Pick the candidates and sources to compare first.')
  if (!prompts.length) throw new Error('Write at least one test prompt first.')
  for (const column of columns) {
    if (column.kind === 'candidate') {
      const candidate = candidateOf(experiment, column.id)
      if (candidate.status === 'failed' || candidate.status === 'cancelled') throw new Error(`"${candidate.name}" did not merge; merge it again first.`)
    } else {
      const source = experiment.sources.find((item) => item.id === column.id)
      if (!source) throw new Error('A source to render is no longer in this experiment.')
      if (source.feeds !== 'model') throw new Error(`"${source.name}" is not a model, so it cannot be rendered as a baseline.`)
    }
  }
  // whatever is drawn shows on the board: a column rendered (by the agent, a plot, a row) that the board lacks joins it
  const missing = columns.filter((column) => !experiment.tests.columns.some((item) => item.kind === column.kind && item.id === column.id))
  if (missing.length) await merge.store.updateExperiment(input.id, (current) => ({ ...current, tests: { ...current.tests, columns: [...current.tests.columns, ...missing.filter((column) => !current.tests.columns.some((item) => item.kind === column.kind && item.id === column.id))] } }))
  const existing = await merge.store.renders(input.id)
  const made: MergeRender[] = []
  let skipped = 0
  const now = Date.now()
  for (const column of columns) {
    for (const prompt of prompts as MergeTestPrompt[]) {
      const same = (render: MergeRender) => render.column.kind === column.kind && render.column.id === column.id && render.prompt === prompt.prompt && render.seed === prompt.seed
      if (existing.some((render) => same(render) && render.status !== 'failed' && render.status !== 'cancelled') || made.some(same)) { skipped++; continue }
      made.push({
        id: uuidv7(), column, prompt: prompt.prompt, seed: prompt.seed, status: 'queued', error: null, progress: null, createdAt: now, finishedAt: null, score: null, note: null, parameters: null,
      })
    }
  }
  if (made.length) {
    await merge.store.addRenders(input.id, made)
    await merge.jobs.renderQueued(input.id, made.map((render) => render.id))
  }
  return { renders: made, skipped }
}

export const cancelRender = async (merge: MergeBackend, input: { id: string; render: string }) => ({ cancelled: await merge.jobs.cancel(input.id, { render: input.render }) })

export async function deleteRenders(merge: MergeBackend, input: { id: string; renders: string[] }) {
  for (const render of input.renders) await merge.jobs.cancel(input.id, { render })
  return { removed: await merge.store.deleteRenders(input.id, input.renders) }
}

/** Scores a finished render (0-10) with an optional note; null clears the score. */
export const rateRender = (merge: MergeBackend, input: { id: string; render: string; score: number | null; note?: string | null }) =>
  merge.store.updateRender(input.id, input.render, (render) => ({
    ...render, score: input.score === null ? null : Math.max(0, Math.min(10, input.score)), note: input.note === undefined ? render.note : input.note,
  }))

export const cancelMergeWork = async (merge: MergeBackend, input: { id: string; candidate?: string; render?: string; analysis?: string }) => ({
  cancelled: await jobsV2(merge.jobs).cancel(input.id, input.candidate || input.render || input.analysis ? { candidate: input.candidate, render: input.render, analysis: input.analysis } : undefined),
})

// ---- Save ---------------------------------------------------------------------------------

/** A form for a candidate with its fields prefilled from the experiment: name, the parents' trigger words (models first), the base model's name. */
function formFor(experiment: MergeExperiment, candidate: MergeCandidate): MergeSaveForm {
  const anchor = anchorSource(experiment, candidate.recipe)
  const ordered = [...experiment.sources].sort((a, b) => Number(b.feeds === 'model') - Number(a.feeds === 'model'))
  return {
    candidate: candidate.id, name: `${experiment.name} ${candidate.name}`, version: '', description: recipeSummary(candidate.recipe, experiment.sources),
    triggerWords: [...new Set(ordered.flatMap((source) => source.triggerWords))], tags: [], baseModel: anchor?.name ?? '', nsfw: false,
    parts: { model: candidate.recipe.kind === 'model', textEncoder: false, vae: false, lora: candidate.recipe.kind === 'lora' ? { rank: candidate.recipe.lora?.rank ?? 64 } : null },
    previews: [], fastCopy: false,
  }
}

/** Fills the save form (the agent's `fill_save_form`, the dialog's draft): only the fields given change. Never saves. */
export async function fillSaveForm(merge: MergeBackend, input: { id: string; form: Partial<MergeSaveForm> & { candidate: string } }) {
  return await merge.store.updateExperiment(input.id, (experiment) => {
    const candidate = candidateOf(experiment, input.form.candidate)
    const base = experiment.saveForm?.candidate === candidate.id ? experiment.saveForm : formFor(experiment, candidate)
    const form: MergeSaveForm = { ...base, ...input.form, parts: { ...base.parts, ...input.form.parts }, candidate: candidate.id }
    form.previews = form.previews.slice(0, 4)
    return { ...experiment, saveForm: form }
  })
}

/** Save (the user's, from the dialog): merges at full precision into the model library and registers the parts with their lineage. Waits for it. */
export async function saveCandidate(merge: MergeBackend, input: { id: string; form: MergeSaveForm }) {
  return await saveMergeCandidate(input, { store: merge.store, jobs: merge.jobs, weightroom, policies: readPolicies })
}

// ---- Analyses -----------------------------------------------------------------------------

const PARTS = { model: 'model', text_encoder: 'textEncoder', vae: 'vae' } as const

/** The analysis spec the experiment can run (every source exists and feeds the component), with the sample made explicit; plain-English errors otherwise. */
function checkAnalysisSpec(experiment: MergeExperiment, spec: MergeAnalysisSpec, defaultSample: number): MergeAnalysisSpec {
  if (!experiment.architecture) throw new Error('Add a model source first: an analysis reads the models you add.')
  if (experiment.mergeKind === 'lora') throw new Error('Analyses compare the weights of models; this experiment merges LoRAs.')
  if (!(spec.component in PARTS)) throw new Error('An analysis reads the model, the text encoder or the VAE.')
  const sample = Number.isFinite(spec.sample) && spec.sample > 0 ? Math.min(1, spec.sample) : defaultSample
  const source = (letter: string) => {
    const found = experiment.sources.find((item) => item.id === letter)
    if (!found) throw new Error(`There is no source ${letter} in this experiment.`)
    if (found.feeds !== spec.component) throw new Error(`"${found.name}" (${letter}) is not a ${spec.component.replace('_', ' ')}, so it cannot be analyzed as one.`)
    return found
  }
  const unique = (letters: string[]) => [...new Set(letters)]
  if (spec.kind === 'compare') {
    const members = unique([...spec.members, spec.anchor])
    if (members.length < 2) throw new Error('Compare needs at least two models.')
    members.forEach(source)
    if (spec.base) source(spec.base)
    return { ...spec, members, sample }
  }
  if (spec.kind === 'decompose') {
    const parents = unique(spec.parents).filter((letter) => letter !== spec.target)
    if (!parents.length) throw new Error('Decompose needs at least one parent to explain the target with.')
    if (!spec.base) throw new Error('Decompose needs the base model the parents and the target grew from.')
    for (const letter of [spec.target, spec.base, ...parents]) source(letter)
    return { ...spec, parents, sample }
  }
  const candidate = experiment.candidates.find((item) => item.id === spec.candidate)
  if (!candidate) throw new Error('The candidate to analyze no longer exists.')
  if (candidate.status === 'failed' || candidate.status === 'cancelled') throw new Error(`"${candidate.name}" did not merge, so there is nothing to analyze.`)
  if (candidate.recipe[PARTS[spec.component]].mode === 'engine') throw new Error(`"${candidate.name}" does not change the ${spec.component.replace('_', ' ')}: it is the engine's own.`)
  const members = unique(spec.members)
  if (!members.length) throw new Error('Pick the sources to compare the candidate with.')
  members.forEach(source)
  return { ...spec, members, sample }
}

const analysisName = (experiment: MergeExperiment, spec: MergeAnalysisSpec) => {
  const part = spec.component === 'model' ? '' : ` · ${spec.component.replace('_', ' ')}`
  if (spec.kind === 'compare') return `Compare ${spec.members.join(' ')}${part}`
  if (spec.kind === 'decompose') return `Decompose ${spec.target}${part}`
  return `Contribution ${experiment.candidates.find((item) => item.id === spec.candidate)?.name ?? ''}${part}`.trim()
}

/** Queues an analysis of the experiment's models (compare, decompose or contribution); the engine streams them tensor by tensor, so it takes minutes, not seconds. */
export async function startAnalysis(merge: MergeBackend, input: { id: string; name?: string; spec: MergeAnalysisSpec }): Promise<MergeAnalysis> {
  const [experiment, policy] = await Promise.all([requireExperiment(merge, input.id), policiesOf()])
  const spec = checkAnalysisSpec(experiment, input.spec, policy.analysisSample)
  const made: MergeAnalysis = {
    id: uuidv7(), name: input.name?.trim() || analysisName(experiment, spec), spec, createdAt: Date.now(), finishedAt: null, status: 'queued', progress: null, error: null, key: null,
  }
  await merge.store.updateExperiment(input.id, (current) => {
    if ((current.analyses ?? []).length >= policy.analysesMax) throw new Error(`An experiment holds at most ${policy.analysesMax} analyses. Delete some first.`)
    return { ...current, analyses: [...current.analyses ?? [], made] }
  })
  await jobsV2(merge.jobs).analyze(input.id, made.id)
  return made
}

const analysisOf = (experiment: MergeExperiment, id: string): MergeAnalysis => {
  const found = (experiment.analyses ?? []).find((item) => item.id === id)
  if (!found) throw new Error('This analysis no longer exists.')
  return found
}

/** Stops an analysis that is waiting or running (it keeps its place in the list as cancelled). */
export async function cancelAnalysis(merge: MergeBackend, input: { id: string; analysis: string }): Promise<{ cancelled: number }> {
  const experiment = await requireExperiment(merge, input.id)
  const found = analysisOf(experiment, input.analysis)
  const cancelled = await jobsV2(merge.jobs).cancel(input.id, { analysis: input.analysis })
  // an analysis the queue no longer holds (a restart ended it) is only a stale line in the document
  if (!cancelled && (found.status === 'queued' || found.status === 'running')) {
    await merge.store.updateExperiment(input.id, (current) => ({
      ...current, analyses: (current.analyses ?? []).map((item) => item.id === input.analysis ? { ...item, status: 'cancelled' as const, progress: null, finishedAt: Date.now() } : item),
    }))
  }
  return { cancelled }
}

/** Removes an analysis with its result (stopping it first); a matrix overlay that showed it is cleared. */
export async function deleteAnalysis(merge: MergeBackend, input: { id: string; analysis: string }): Promise<MergeExperiment> {
  analysisOf(await requireExperiment(merge, input.id), input.analysis)
  await jobsV2(merge.jobs).cancel(input.id, { analysis: input.analysis })
  await v2(merge.store).deleteAnalysisResult(input.id, input.analysis)
  return await merge.store.updateExperiment(input.id, (current) => ({
    ...current, analyses: (current.analyses ?? []).filter((item) => item.id !== input.analysis),
    view: current.view.overlay?.analysis === input.analysis ? { ...current.view, overlay: { analysis: null, metric: null, source: null } } : current.view,
  }))
}

/** A finished analysis's numbers (null while it has none: it is waiting, running, failed or its file is gone). */
export async function analysisResult(merge: MergeBackend, input: { id: string; analysis: string }): Promise<MergeAnalysisResult | null> {
  const found = analysisOf(await requireExperiment(merge, input.id), input.analysis)
  return found.status === 'complete' ? await v2(merge.store).analysisResult(input.id, input.analysis) : null
}

// ---- Presets ------------------------------------------------------------------------------

export const presets = (merge: MergeBackend): Promise<MergePresetLibrary> => v2(merge.store).presets()

/** Keeps a weights map under a name for an architecture and component; the same name there is replaced. */
export async function savePreset(merge: MergeBackend, input: { name: string; architecture: MergeArchitectureId; component: MergeComponent; weights: MergeWeights }): Promise<MergePreset> {
  const name = input.name.trim().slice(0, 200)
  if (!name) throw new Error('Name the preset first.')
  const same = (preset: MergePreset) => preset.name.toLowerCase() === name.toLowerCase() && preset.architecture === input.architecture && preset.component === input.component
  const library = await v2(merge.store).updatePresets((current) => {
    const old = current.presets.find(same)
    const preset: MergePreset = { id: old?.id ?? uuidv7(), name, architecture: input.architecture, component: input.component, weights: structuredClone(input.weights), createdAt: old?.createdAt ?? Date.now() }
    return { ...current, presets: old ? current.presets.map((item) => item === old ? preset : item) : [...current.presets, preset] }
  })
  return library.presets.find(same)!
}

export async function deletePreset(merge: MergeBackend, input: { preset: string }): Promise<MergePresetLibrary> {
  return await v2(merge.store).updatePresets((current) => {
    if (!current.presets.some((item) => item.id === input.preset)) throw new Error('This preset no longer exists.')
    return { ...current, presets: current.presets.filter((item) => item.id !== input.preset) }
  })
}

// ---- Lineage, import and export -----------------------------------------------------------

/** Makes a candidate's recipe the working recipe and selects it, so the next merge is its child. */
export const forkCandidate = (merge: MergeBackend, input: { id: string; candidate: string }) =>
  merge.store.updateExperiment(input.id, (experiment) => {
    const candidate = candidateOf(experiment, input.candidate)
    return { ...experiment, recipe: structuredClone(candidate.recipe), view: { ...experiment.view, candidate: candidate.id } }
  })

/** The recipe with every source reference passed through `to` (the letters of an imported recipe become the experiment's own); node ids are left alone. */
function mapRefs(recipe: MergeRecipe, to: (ref: string) => string): MergeRecipe {
  const one = (ref: string | null) => ref === null ? null : to(ref)
  const component = (value: ComponentRecipe): ComponentRecipe => {
    if (value.mode === 'keep') return { ...value, source: to(value.source) }
    if (value.mode === 'merge') return { ...value, base: one(value.base), inputs: value.inputs.map((item) => ({ ...item, source: to(item.source) })) }
    if (value.mode === 'graph') return { ...value, nodes: value.nodes.map((node) => ({ ...node, base: one(node.base), inputs: node.inputs.map((item) => ({ ...item, ref: to(item.ref) })) })) }
    return value
  }
  return {
    ...recipe, model: component(recipe.model), textEncoder: component(recipe.textEncoder), vae: component(recipe.vae),
    loras: recipe.loras.map((lora) => ({ ...lora, source: to(lora.source) })),
    lora: recipe.lora ? { ...recipe.lora, base: one(recipe.lora.base) } : null,
  }
}

/**
 * Sets the working recipe from an exported recipe's text. The sources it names are found in the experiment, else in the model
 * library (by file hash, then by name) and added; when the library lacks one, nothing is added and the error says which.
 */
export async function importRecipe(merge: MergeBackend, input: { id: string; text: string }): Promise<{
  experiment: MergeExperiment; added: { from: string; to: string; name: string }[]; warnings: string[]
}> {
  const experiment = await requireExperiment(merge, input.id)
  const parsed = parseRecipeImport(input.text)
  if ('problem' in parsed) throw new Error(parsed.problem)
  const { recipe } = parsed
  if (recipe.kind !== experiment.mergeKind) throw new Error(`This experiment merges ${experiment.mergeKind}s; the recipe merges ${recipe.kind}s.`)
  if (experiment.architecture && recipe.architecture !== experiment.architecture) throw new Error(`This experiment is ${experiment.architecture}; the recipe is for ${recipe.architecture}.`)
  const used = new Set<string>()
  mapRefs(recipe, (ref) => { used.add(ref); return ref })
  const wanted = parsed.sources.filter((item) => used.has(item.id))
  const client = clientOf()
  const index = wanted.some((item) => !experiment.sources.some((own) => (item.sha256 && own.sha256 === item.sha256) || (item.record && own.record === item.record)))
    ? await libraryIndex(client, (await readPolicies()).models.listLimit) : []
  const found = new Map<string, { record: string; feeds: SourceFeeds }>()
  const missing: string[] = []
  const warnings: string[] = []
  for (const item of wanted) {
    const own = experiment.sources.find((candidate) => (item.sha256 && candidate.sha256 === item.sha256) || (item.record && candidate.record === item.record))
    if (own) { found.set(item.id, { record: own.record, feeds: own.feeds }); continue }
    const match = await findLibrarySource(client, index, { name: item.name, record: item.record, sha256: item.sha256 })
    if (!match) { missing.push(item.name); continue }
    if (!match.exact) warnings.push(`"${item.name}": the library's model of that name is a different file than the recipe's.`)
    found.set(item.id, match)
  }
  if (missing.length) throw new Error(`The model library does not have ${missing.map((name) => `"${name}"`).join(', ')}. Download ${missing.length === 1 ? 'it' : 'them'} first, then import the recipe again.`)
  const added: { from: string; to: string; name: string }[] = []
  for (const match of found.values()) {
    if ((await requireExperiment(merge, input.id)).sources.some((own) => own.record === match.record)) continue
    await addSource(merge, { id: input.id, record: match.record, feeds: match.feeds })
  }
  const current = await requireExperiment(merge, input.id)
  const before = new Set(experiment.sources.map((own) => own.id))
  const letters: Record<string, string> = {}
  for (const [from, match] of found) {
    const own = current.sources.find((candidate) => candidate.record === match.record)!
    letters[from] = own.id
    if (!before.has(own.id)) added.push({ from, to: own.id, name: own.name })
  }
  const updated = await updateRecipe(merge, { id: input.id, recipe: mapRefs(recipe, (ref) => letters[ref] ?? ref) })
  return { experiment: updated, added, warnings }
}

/** A candidate as text to share: its recipe (with the names, records and hashes of its sources) and the ComfyUI workflow that runs it. */
export async function exportCandidate(merge: MergeBackend, input: { id: string; candidate: string }): Promise<{ recipe: string; workflow: string }> {
  const experiment = await requireExperiment(merge, input.id)
  const candidate = candidateOf(experiment, input.candidate)
  return { recipe: recipeExport(candidate.recipe, experiment.sources), workflow: await jobsV2(merge.jobs).exportWorkflow(input.id, input.candidate) }
}

// ---- Model cards --------------------------------------------------------------------------

export type MergeModelCard = {
  title: string; text: string; triggerWords: string[]; baseModel: string | null
  examples: { prompt: string; settings: string | null }[]
  /** how the file says it was merged: the library's lineage, else the file's own metadata */
  mergeInfo: string | null
}

/** A library model's page for the ingredient sheet: its text, trigger words, example prompts and how it was merged. */
export async function modelCard(merge: MergeBackend, input: { record: string }): Promise<MergeModelCard> {
  void merge
  const client = clientOf()
  const found = await modelDocsFor(client, input.record, (await readPolicies()).models)
  if (!found) throw new Error('The model library could not be read for this model. Check that it is running.')
  const { docs } = found
  let mergeInfo: string | null = null
  if (docs.lineage?.via === 'merge') {
    const parents = docs.lineage.parents.map((parent) => parent.name)
    mergeInfo = `Merged${docs.lineage.method ? ` (${docs.lineage.method})` : ''}${parents.length ? ` from ${parents.join(', ')}` : ''}.`
  } else {
    const tensors = await tensorsOf(client, input.record, null).catch(() => null)
    mergeInfo = mergeInfoOf(tensors ? [...tensors.files].sort((a, b) => b.tensors.length - a.tensors.length)[0]?.metadata : undefined)
  }
  return {
    title: docs.title, text: docs.text, triggerWords: docs.triggerWords, baseModel: docs.baseModel,
    examples: docs.examples.map((example) => ({ prompt: example.prompt, settings: example.settings ?? null })), mergeInfo,
  }
}

/** The default merge backend (the open workspace's store and the process's queue), for the API functions. */
export const mergeBackend: MergeBackend = { store: mergeStore, jobs: mergeJobs }
