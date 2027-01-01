import type { AgentServices } from '~/server/agents/services'
import type { MergeExperiment, MergeRender, MergeResidency } from '../../../contracts/merge'
import { modelStudioBackend } from '../../context'
import * as merge from '../service'
import * as runs from '../runs'
import * as traces from '../trace'

/**
 * The Merge Exp service (server/merge/service.ts, runs.ts for plots and the optimizer, trace.ts for activation traces and
 * regions) as the agent's tools call it: the turn's services in, the workspace's merge backend found from them, the same
 * functions the page's API runs. Nothing here decides anything of its own.
 */
const backend = (services: AgentServices) => modelStudioBackend(services).merge
type Input<F extends (backend: never, input: never) => unknown> = Parameters<F>[1]

export async function readExperiment(services: AgentServices, id: string): Promise<MergeExperiment> {
  const experiment = await backend(services).store.experiment(id)
  if (!experiment) throw new Error('This experiment no longer exists.')
  return experiment
}

export const readRenders = (services: AgentServices, id: string): Promise<MergeRender[]> => backend(services).store.renders(id)
export const readResidency = (services: AgentServices): Promise<MergeResidency> => merge.mergeResidency(backend(services))

/** The layout source's logical tensors of the model component (their normalized keys, shapes and quantization), or none when not read yet. */
export async function readTensors(services: AgentServices, id: string) {
  return (await merge.experimentView(backend(services), { id })).tensors?.model ?? null
}

/** A finished render's picture, or an error when it has none. */
export async function renderPicture(services: AgentServices, input: { id: string; render: string }): Promise<Uint8Array> {
  const bytes = await backend(services).store.readImage(input.id, input.render)
  if (!bytes) throw new Error(`Render ${input.render} has no picture.`)
  return bytes
}

/** A render's trace as the store keeps it (its header and the maps), or null. */
export const readTrace = (services: AgentServices, input: Input<typeof traces.readTrace>) => traces.readTrace(backend(services), input)
/** A region's mask picture, or null. */
export const readMask = (services: AgentServices, input: { id: string; render: string; mask: string }) => (backend(services).store as traces.TraceStore).readMask(input.id, input.render, input.mask)

export const sourceOptions = (services: AgentServices, input: Input<typeof merge.listSourceOptions>) => merge.listSourceOptions(backend(services), input)
export const addSource = (services: AgentServices, input: Input<typeof merge.addSource>) => merge.addSource(backend(services), input)
export const removeSource = (services: AgentServices, input: Input<typeof merge.removeSource>) => merge.removeSource(backend(services), input)
export const replaceSource = (services: AgentServices, input: Input<typeof merge.replaceSource>) => merge.replaceSource(backend(services), input)
export const updateRecipe = (services: AgentServices, input: Input<typeof merge.updateRecipe>) => merge.updateRecipe(backend(services), input)
export const mergeCandidate = (services: AgentServices, input: Input<typeof merge.mergeCandidate>) => merge.mergeCandidate(backend(services), input)
export const sweep = (services: AgentServices, input: Input<typeof merge.sweep>) => merge.sweep(backend(services), input)
export const dropCandidates = (services: AgentServices, input: Input<typeof merge.dropCandidates>) => merge.dropCandidates(backend(services), input)
export const setTests = (services: AgentServices, input: Input<typeof merge.setTests>) => merge.setTests(backend(services), input)
export const renderTests = (services: AgentServices, input: Input<typeof merge.renderTests>) => merge.renderTests(backend(services), input)
export const cancelRender = (services: AgentServices, input: Input<typeof merge.cancelRender>) => merge.cancelRender(backend(services), input)
export const setRenderScore = (services: AgentServices, input: Input<typeof merge.rateRender>) => merge.rateRender(backend(services), input)
export const fillSaveForm = (services: AgentServices, input: Input<typeof merge.fillSaveForm>) => merge.fillSaveForm(backend(services), input)
export const setStatus = (services: AgentServices, input: Input<typeof merge.setStatus>) => merge.setStatus(backend(services), input)

// ---- Analyses, presets, lineage and exchange (server/merge/service.ts) ----

export const startAnalysis = (services: AgentServices, input: Input<typeof merge.startAnalysis>) => merge.startAnalysis(backend(services), input)
export const cancelAnalysis = (services: AgentServices, input: Input<typeof merge.cancelAnalysis>) => merge.cancelAnalysis(backend(services), input)
export const deleteAnalysis = (services: AgentServices, input: Input<typeof merge.deleteAnalysis>) => merge.deleteAnalysis(backend(services), input)
export const analysisResult = (services: AgentServices, input: Input<typeof merge.analysisResult>) => merge.analysisResult(backend(services), input)
export const readPresets = (services: AgentServices) => merge.presets(backend(services))
export const savePreset = (services: AgentServices, input: Input<typeof merge.savePreset>) => merge.savePreset(backend(services), input)
export const deletePreset = (services: AgentServices, input: Input<typeof merge.deletePreset>) => merge.deletePreset(backend(services), input)
export const forkCandidate = (services: AgentServices, input: Input<typeof merge.forkCandidate>) => merge.forkCandidate(backend(services), input)
export const importRecipe = (services: AgentServices, input: Input<typeof merge.importRecipe>) => merge.importRecipe(backend(services), input)
export const exportCandidate = (services: AgentServices, input: Input<typeof merge.exportCandidate>) => merge.exportCandidate(backend(services), input)

// ---- XY plots and the optimizer (server/merge/runs.ts) ----

export const startPlot = (services: AgentServices, input: Input<typeof runs.startPlot>) => runs.startPlot(backend(services), input)
export const cancelPlot = (services: AgentServices, input: Input<typeof runs.cancelPlot>) => runs.cancelPlot(backend(services), input)
export const deletePlot = (services: AgentServices, input: Input<typeof runs.deletePlot>) => runs.deletePlot(backend(services), input)
export const startOptimization = (services: AgentServices, input: Input<typeof runs.startOptimization>) => runs.startOptimization(backend(services), input)
export const stopOptimization = (services: AgentServices, input: Input<typeof runs.stopOptimization>) => runs.stopOptimization(backend(services), input)
export const deleteOptimization = (services: AgentServices, input: Input<typeof runs.deleteOptimization>) => runs.deleteOptimization(backend(services), input)
export const applyBest = (services: AgentServices, input: Input<typeof runs.applyBest>) => runs.applyBest(backend(services), input)

// ---- Activation traces and regions (server/merge/trace.ts) ----

export const traceRender = (services: AgentServices, input: Input<typeof traces.traceRender>) => traces.traceRender(backend(services), input)
export const cancelTrace = (services: AgentServices, input: Input<typeof traces.cancelTrace>) => traces.cancelTrace(backend(services), input)
export const segmentRender = (services: AgentServices, input: Input<typeof traces.segmentRender>) => traces.segmentRender(backend(services), input)
export const idleTraces = (services: AgentServices, input: Input<typeof traces.idleTraces>) => traces.idleTraces(backend(services), input)
export const renderActivations = (services: AgentServices, input: Input<typeof traces.renderActivations>) => traces.renderActivations(backend(services), input)
export const takeWeights = (services: AgentServices, input: Input<typeof traces.takeWeights>) => traces.takeWeights(backend(services), input)
