import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import { resources } from '~/lib/events/resources'
import type { ImageJob } from '~/lib/image-runs/types'
import { applying } from '~/lib/query-scope'
import { withTabSession } from '~/lib/session/tab-session'
import type {
  MergeAnalysis, MergeAnalysisResult, MergeAnalysisSpec, MergeArchitectureId, MergeCandidate, MergeCandidateOrigin, MergeComponent, MergeExperiment, MergeInput, MergeLibrary, MergePreset, MergePresetLibrary,
  MergeRecipe, MergeRender, MergeResidency, MergeSaveForm, MergeSource, MergeSweepSpec, MergeTestColumn, MergeTestPrompt, MergeTestSetup, MergeWeights,
} from '~/plugins/model-studio/contracts/merge'
import { forgeIdSchema } from '~/plugins/model-studio/contracts/validation'
import type { ExperimentView, MergeModelCard } from '~/plugins/model-studio/server/merge/service'

/**
 * Server functions and queries for Merge Exp (src/plugins/model-studio/server/merge/). Each handler is a thin call into
 * server/merge/service.ts, the implementation the Merge agent's tools share. The experiments' documents are files of the
 * workspace, so the queries refetch on their file events; a run event only patches the live run into the queue.
 */
const id = forgeIdSchema
const experimentRequest = v.strictObject({ id })
const feedsSchema = v.picklist(['model', 'text_encoder', 'vae', 'lora'])
/** Structured inputs are checked by the domain (validateRecipe, the store); here they only have to be objects. */
const shaped = <T>() => v.custom<T>((value) => typeof value === 'object' && value !== null)
const service = async () => import('~/plugins/model-studio/server/merge/service')
const backend = async () => (await service()).mergeBackend

/**
 * The experiment as its page shows it: the experiment, its renders, the merge engine's RAM and the work queue, plus the layout
 * source's logical tensors per component (`tensors`) and each source's merge info from its file (`mergeInfo`, by letter).
 */
export type MergeExperimentView = ExperimentView
export type { MergeModelCard }
/** A source the picker offers, with whether and why it does not fit the experiment. */
export type MergeSourceOption = MergeSource & { compatible: boolean; problem: string | null }

// ---- Experiments --------------------------------------------------------------------------

export const getMergeLibrary = createServerFn({ method: 'GET' }).handler(async (): Promise<MergeLibrary> => (await service()).mergeLibrary(await backend()))

export const getMergeExperiment = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(experimentRequest, value))
  .handler(async ({ data }): Promise<MergeExperimentView> => (await service()).experimentView(await backend(), data))

/** The merge engine's RAM: what is resident, the budget and the host's room. */
export const getMergeResidency = createServerFn({ method: 'GET' }).handler(async (): Promise<MergeResidency> => (await service()).mergeResidency(await backend()))

export const createMergeExperiment = createServerFn({ method: 'POST' })
  .validator((value: { name: string; mergeKind: 'model' | 'lora'; architecture?: MergeArchitectureId | null }) => v.parse(v.strictObject({
    name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(200)), mergeKind: v.picklist(['model', 'lora']),
    architecture: v.optional(v.nullable(v.picklist(['krea2', 'qwen-image-2.1', 'flux1', 'flux3-klein', 'sdxl', 'generic']))),
  }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).createExperiment(await backend(), data))

export const renameMergeExperiment = createServerFn({ method: 'POST' })
  .validator((value: { id: string; name: string }) => v.parse(v.strictObject({ id, name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(200)) }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).renameExperiment(await backend(), data))

/** Deletes the experiment: its agent stops first, then its work, its RAM and its files. */
export const deleteMergeExperiment = createServerFn({ method: 'POST' })
  .validator((value: { id: string }) => v.parse(experimentRequest, value))
  .handler(async ({ data }) => {
    const { agentSessions } = await import('~/server/agents/sessions')
    await agentSessions.forget('merge-exp', data.id)
    return (await service()).deleteExperiment(await backend(), data)
  })

/** The experiment the page opens next. */
export const setCurrentMergeExperiment = createServerFn({ method: 'POST' })
  .validator((value: { id: string | null }) => v.parse(v.strictObject({ id: v.nullable(id) }), value))
  .handler(async ({ data }): Promise<MergeLibrary> => (await service()).setCurrentExperiment(await backend(), data))

export const setMergeView = createServerFn({ method: 'POST' })
  .validator((value: { id: string; view: MergeExperiment['view'] }) => v.parse(v.strictObject({ id, view: shaped<MergeExperiment['view']>() }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).setView(await backend(), data))

// ---- Sources and recipe -------------------------------------------------------------------

/** The library's models that can feed a component, with whether each fits the experiment (and why not). */
export const mergeSourceOptions = createServerFn({ method: 'POST' })
  .validator((value: { id: string; feeds: MergeSource['feeds']; query?: string }) =>
    v.parse(v.strictObject({ id, feeds: feedsSchema, query: v.optional(v.pipe(v.string(), v.maxLength(200))) }), value))
  .handler(async ({ data }): Promise<{ options: MergeSourceOption[] }> => (await service()).listSourceOptions(await backend(), data))

export const addMergeSource = createServerFn({ method: 'POST' })
  .validator((value: { id: string; record: string; feeds: MergeSource['feeds'] }) =>
    v.parse(v.strictObject({ id, record: v.pipe(v.string(), v.minLength(1), v.maxLength(200)), feeds: feedsSchema }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).addSource(await backend(), data))

export const replaceMergeSource = createServerFn({ method: 'POST' })
  .validator((value: { id: string; source: string; record: string }) =>
    v.parse(v.strictObject({ id, source: v.pipe(v.string(), v.minLength(1), v.maxLength(4)), record: v.pipe(v.string(), v.minLength(1), v.maxLength(200)) }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).replaceSource(await backend(), data))

export const removeMergeSource = createServerFn({ method: 'POST' })
  .validator((value: { id: string; source: string }) => v.parse(v.strictObject({ id, source: v.pipe(v.string(), v.minLength(1), v.maxLength(4)) }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).removeSource(await backend(), data))

export const updateMergeRecipe = createServerFn({ method: 'POST' })
  .validator((value: { id: string; recipe: MergeRecipe }) => v.parse(v.strictObject({ id, recipe: shaped<MergeRecipe>() }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).updateRecipe(await backend(), data))

export const setMergeInputs = createServerFn({ method: 'POST' })
  .validator((value: { id: string; component: 'model' | 'textEncoder' | 'vae'; base?: string | null; inputs: MergeInput[] }) =>
    v.parse(v.strictObject({
      id, component: v.picklist(['model', 'textEncoder', 'vae']), base: v.optional(v.nullable(v.string())),
      inputs: v.array(v.strictObject({ source: v.string(), weight: v.pipe(v.number(), v.finite()) })),
    }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).setInputs(await backend(), data))

// ---- Candidates ---------------------------------------------------------------------------

/** Merges the working recipe into a new candidate (a child of `parent`, by default the selected candidate); it runs after this call returns. */
export const mergeCandidate = createServerFn({ method: 'POST' })
  .validator((value: { id: string; name?: string; parent?: string | null; origin?: MergeCandidateOrigin }) =>
    v.parse(v.strictObject({
      id, name: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(200))), parent: v.optional(v.nullable(id)),
      origin: v.optional(v.picklist(['manual', 'sweep', 'plot', 'optimizer', 'agent', 'import'])),
    }), value))
  .handler(async ({ data }): Promise<MergeCandidate> => (await service()).mergeCandidate(await backend(), data))

export const sweepMerge = createServerFn({ method: 'POST' })
  .validator((value: { id: string; sweep: MergeSweepSpec; render: boolean }) => v.parse(v.strictObject({ id, sweep: shaped<MergeSweepSpec>(), render: v.boolean() }), value))
  .handler(async ({ data }): Promise<MergeCandidate[]> => (await service()).sweep(await backend(), data))

export const deleteMergeCandidate = createServerFn({ method: 'POST' })
  .validator((value: { id: string; candidate: string }) => v.parse(v.strictObject({ id, candidate: id }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).deleteCandidate(await backend(), data))

export const renameMergeCandidate = createServerFn({ method: 'POST' })
  .validator((value: { id: string; candidate: string; name: string }) => v.parse(v.strictObject({ id, candidate: id, name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(200)) }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).renameCandidate(await backend(), data))

/** Frees candidates (or all) from the engine's RAM; they merge again from their recipes when used. */
export const dropMergeCandidates = createServerFn({ method: 'POST' })
  .validator((value: { id: string; candidates?: string[]; all?: boolean }) =>
    v.parse(v.strictObject({ id, candidates: v.optional(v.array(id)), all: v.optional(v.boolean()) }), value))
  .handler(async ({ data }): Promise<{ dropped: number; freed: number }> => (await service()).dropCandidates(await backend(), data))

// ---- Tests --------------------------------------------------------------------------------

export const setMergeTests = createServerFn({ method: 'POST' })
  .validator((value: { id: string; prompts: MergeTestPrompt[]; setup: MergeTestSetup; columns: MergeTestColumn[] }) =>
    v.parse(v.strictObject({ id, prompts: v.array(shaped<MergeTestPrompt>()), setup: shaped<MergeTestSetup>(), columns: v.array(shaped<MergeTestColumn>()) }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).setTests(await backend(), data))

/** Queues the renders that are missing for the columns x prompts (the experiment's own when none are given). */
export const renderMergeTests = createServerFn({ method: 'POST' })
  .validator((value: { id: string; columns?: MergeTestColumn[]; prompts?: string[] }) =>
    v.parse(v.strictObject({ id, columns: v.optional(v.array(shaped<MergeTestColumn>())), prompts: v.optional(v.array(v.string())) }), value))
  .handler(async ({ data }): Promise<{ renders: MergeRender[]; skipped: number }> => (await service()).renderTests(await backend(), data))

export const cancelMergeRender = createServerFn({ method: 'POST' })
  .validator((value: { id: string; render: string }) => v.parse(v.strictObject({ id, render: id }), value))
  .handler(async ({ data }) => (await service()).cancelRender(await backend(), data))

export const deleteMergeRenders = createServerFn({ method: 'POST' })
  .validator((value: { id: string; renders: string[] }) => v.parse(v.strictObject({ id, renders: v.pipe(v.array(id), v.minLength(1), v.maxLength(5000)) }), value))
  .handler(async ({ data }) => (await service()).deleteRenders(await backend(), data))

export const rateMergeRender = createServerFn({ method: 'POST' })
  .validator((value: { id: string; render: string; score: number | null; note?: string | null }) =>
    v.parse(v.strictObject({ id, render: id, score: v.nullable(v.pipe(v.number(), v.minValue(0), v.maxValue(10))), note: v.optional(v.nullable(v.pipe(v.string(), v.maxLength(2000)))) }), value))
  .handler(async ({ data }): Promise<MergeRender> => (await service()).rateRender(await backend(), data))

/** Stops queued and running work: one candidate's merge, one render, or all of the experiment's (also the plugin's cleanup when it is disabled: no id stops every workspace's). */
export const cancelMergeWork = createServerFn({ method: 'POST' })
  .validator((value: { id?: string; candidate?: string; render?: string; analysis?: string } | undefined) =>
    v.parse(v.optional(v.strictObject({ id: v.optional(id), candidate: v.optional(id), render: v.optional(id), analysis: v.optional(id) })), value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => {
    const merge = await backend()
    if (!data?.id) { await merge.jobs.cancelAll('Merge Exp was turned off.'); return { cancelled: 0 } }
    return (await service()).cancelMergeWork(merge, { id: data.id, candidate: data.candidate, render: data.render, analysis: data.analysis })
  })

// ---- Analyses -----------------------------------------------------------------------------

/** Queues an analysis (compare, decompose or contribution) of the experiment's models; the engine reads them tensor by tensor, so it takes a while. */
export const startMergeAnalysis = createServerFn({ method: 'POST' })
  .validator((value: { id: string; name?: string; spec: MergeAnalysisSpec }) =>
    v.parse(v.strictObject({ id, name: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(200))), spec: shaped<MergeAnalysisSpec>() }), value))
  .handler(async ({ data }): Promise<MergeAnalysis> => (await service()).startAnalysis(await backend(), data))

export const cancelMergeAnalysis = createServerFn({ method: 'POST' })
  .validator((value: { id: string; analysis: string }) => v.parse(v.strictObject({ id, analysis: id }), value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => (await service()).cancelAnalysis(await backend(), data))

export const deleteMergeAnalysis = createServerFn({ method: 'POST' })
  .validator((value: { id: string; analysis: string }) => v.parse(v.strictObject({ id, analysis: id }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).deleteAnalysis(await backend(), data))

const getMergeAnalysisResult = createServerFn({ method: 'POST' })
  .validator((value: { id: string; analysis: string }) => v.parse(v.strictObject({ id, analysis: id }), value))
  .handler(async ({ data }): Promise<MergeAnalysisResult | null> => (await service()).analysisResult(await backend(), data))

// ---- Presets, lineage, import and export --------------------------------------------------

const getMergePresets = createServerFn({ method: 'GET' }).handler(async (): Promise<MergePresetLibrary> => (await service()).presets(await backend()))

/** Keeps a weights map under a name (for an architecture and component); the same name there is replaced. */
export const saveMergePreset = createServerFn({ method: 'POST' })
  .validator((value: { name: string; architecture: MergeArchitectureId; component: MergeComponent; weights: MergeWeights }) =>
    v.parse(v.strictObject({
      name: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(200)), architecture: v.picklist(['krea2', 'qwen-image-2.1', 'flux1', 'flux3-klein', 'sdxl', 'generic']),
      component: v.picklist(['model', 'text_encoder', 'vae']), weights: shaped<MergeWeights>(),
    }), value))
  .handler(async ({ data }): Promise<MergePreset> => (await service()).savePreset(await backend(), data))

export const deleteMergePreset = createServerFn({ method: 'POST' })
  .validator((value: { preset: string }) => v.parse(v.strictObject({ preset: id }), value))
  .handler(async ({ data }): Promise<MergePresetLibrary> => (await service()).deletePreset(await backend(), data))

/** Makes a candidate's recipe the working recipe and selects it (the next merge is its child). */
export const forkMergeCandidate = createServerFn({ method: 'POST' })
  .validator((value: { id: string; candidate: string }) => v.parse(v.strictObject({ id, candidate: id }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).forkCandidate(await backend(), data))

/** Sets the working recipe from exported recipe text; the sources it names are added from the model library when they are not in the experiment yet. */
export const importMergeRecipe = createServerFn({ method: 'POST' })
  .validator((value: { id: string; text: string }) => v.parse(v.strictObject({ id, text: v.pipe(v.string(), v.minLength(1), v.maxLength(5_000_000)) }), value))
  .handler(async ({ data }): Promise<{ experiment: MergeExperiment; added: { from: string; to: string; name: string }[]; warnings: string[] }> => (await service()).importRecipe(await backend(), data))

/** A candidate as text to share: its recipe JSON and the ComfyUI workflow JSON that runs it. */
export const exportMergeCandidate = createServerFn({ method: 'POST' })
  .validator((value: { id: string; candidate: string }) => v.parse(v.strictObject({ id, candidate: id }), value))
  .handler(async ({ data }): Promise<{ recipe: string; workflow: string }> => (await service()).exportCandidate(await backend(), data))

const getMergeModelCard = createServerFn({ method: 'POST' })
  .validator((value: { record: string }) => v.parse(v.strictObject({ record: v.pipe(v.string(), v.minLength(1), v.maxLength(200)) }), value))
  .handler(async ({ data }): Promise<MergeModelCard> => (await service()).modelCard(await backend(), data))

// ---- Save ---------------------------------------------------------------------------------

/** Fills the save form (the dialog's draft); only the fields given change. Saving is `saveMergeCandidate`. */
export const fillMergeSaveForm = createServerFn({ method: 'POST' })
  .validator((value: { id: string; form: Partial<MergeSaveForm> & { candidate: string } }) => v.parse(v.strictObject({ id, form: shaped<Partial<MergeSaveForm> & { candidate: string }>() }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await service()).fillSaveForm(await backend(), data))

/** Save (the user's, from the dialog): merges at full precision, writes the parts into the model library with their lineage. Waits for it. */
export const saveMergeCandidate = createServerFn({ method: 'POST' })
  .validator((value: { id: string; form: MergeSaveForm }) => v.parse(v.strictObject({ id, form: shaped<MergeSaveForm>() }), value))
  .handler(async ({ data }): Promise<{ records: NonNullable<MergeCandidate['saved']>['records'] }> => (await service()).saveCandidate(await backend(), data))

// ---- URLs ---------------------------------------------------------------------------------

/** A test render's picture as this tab fetches it (the tab session rides along, as on every image route); `thumb` for a thumbnail. */
export const mergeRenderUrl = (experimentId: string, renderId: string, thumb?: number) =>
  withTabSession(`/api/studio/merge/${encodeURIComponent(experimentId)}/renders/${encodeURIComponent(renderId)}${thumb ? `?thumb=${thumb}` : ''}`)

/** A library model's preview picture as this tab fetches it (404 when it has none: show the letter instead). */
export const mergeModelPreviewUrl = (record: string) => withTabSession(`/api/studio/merge/models/${encodeURIComponent(record)}/preview`)

// ---- Queries ------------------------------------------------------------------------------

export const mergeLibraryQuery = queryOptions({ queryKey: ['merge-library'], queryFn: () => getMergeLibrary(), meta: { reads: [resources.files('workspace', 'studio/merge/library.json')] } })

/** The merge engine's RAM; it changes when a run ends, so it follows run events. */
export const mergeResidencyQuery = queryOptions({ queryKey: ['merge-residency'], queryFn: () => getMergeResidency(), meta: { reads: [resources.run('')] } })

/** A run event for work that runs now brings its live progress into the queue; another run's event changes nothing here (a finished merge or render writes its document, whose file event refetches). */
const applyRun = applying<MergeExperimentView | undefined>((data, event) => {
  if (event.topic !== 'image.run' || !data) return undefined
  const job: ImageJob = event.payload
  if (!data.queue.running.some((item) => item.ownerId === job.ownerId)) return data
  return { ...data, queue: { ...data.queue, running: data.queue.running.map((item) => item.ownerId === job.ownerId ? { ...item, job } : item) } }
})

/** The experiment page's data: the experiment, its renders, the engine's RAM and the queue with each running item's live run. */
export function mergeExperimentQuery(experimentId: string) {
  return queryOptions({
    queryKey: ['merge-experiment', experimentId],
    queryFn: () => getMergeExperiment({ data: { id: experimentId } }),
    meta: { reads: [resources.files('workspace', `studio/merge/${experimentId}/`), resources.run('')], apply: applyRun },
  })
}

/** An analysis's numbers (null until it has finished); the file is written when the analysis completes. */
export const mergeAnalysisResultQuery = (experimentId: string, analysis: string) => queryOptions({
  queryKey: ['merge-analysis', experimentId, analysis],
  queryFn: () => getMergeAnalysisResult({ data: { id: experimentId, analysis } }),
  meta: { reads: [resources.files('workspace', `studio/merge/${experimentId}/analyses/${analysis}.json`)] },
})

/** The user's weight presets (shared by every experiment of the workspace). */
export const mergePresetsQuery = queryOptions({ queryKey: ['merge-presets'], queryFn: () => getMergePresets(), meta: { reads: [resources.files('workspace', 'studio/merge/presets.json')] } })

/** A library model's page (text, trigger words, example prompts, how it was merged); a model's page changes rarely, so it is kept for ten minutes. */
export const mergeModelCardQuery = (record: string) => queryOptions({
  queryKey: ['merge-model-card', record],
  queryFn: () => getMergeModelCard({ data: { record } }),
  staleTime: 10 * 60_000,
})
