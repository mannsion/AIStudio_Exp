import type { AgentDocs } from '~/lib/agent-docs/docs'
import type { ActiveImageInference, ImageInferenceConfig } from '~/lib/image-inference/config'
import { engineRegistry } from '~/lib/engines'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import { readSubjectOverrides, writeSubjectOverrides } from '~/server/agents/subjects'
import type { AgentServices } from '~/server/agents/services'
import { excerpt } from '~/server/agents/tools'
import type { MergeExperiment, MergeRender } from '../../../contracts/merge'
import { MERGE_ARCHITECTURES } from '../../../domain/merge/architectures'
import { analysisLine, baseSourceId, candidateLine, columnLabel, FALLBACK_ENGINE, mean, optimizationLine, plotLine, recipeText, rendersOf, residencyOf, sourceLine, statusWords, weightsStateText } from './work'
import * as service from './service'

/**
 * The merge agent: sees one experiment, its sources, recipe and weights, candidates (status, RAM, scores), test prompts and
 * columns, the Save form and its status card, and works them (agent doc profiles/merge-exp). It is also the image agent of
 * the experiment: its image setup is the experiment's engine on its base source (a generic architecture has no engine, so
 * the guide only borrows another engine's words and there are no test renders). The State also carries a graph recipe's
 * operations and what is still wrong with it, and the experiment's analyses, plots, optimizer runs and activation traces.
 */

/** The experiment's engine as the agent's image setup: its base source as the model, the engine's own steps and LoRAs none. */
export function mergeInferenceConfig(experiment: Pick<MergeExperiment, 'engine' | 'sources' | 'recipe'>): ImageInferenceConfig {
  const base = experiment.recipe ? baseSourceId(experiment.recipe.model) : undefined
  const source = experiment.sources.find((item) => item.id === base && item.feeds === 'model') ?? experiment.sources.find((item) => item.feeds === 'model')
  return { engine: experiment.engine ?? FALLBACK_ENGINE, model: experiment.engine && source ? source.file : '', loras: [], vae: '', clipSkip: null, steps: null, edit: { use: 'generation' } }
}

/** The engine this experiment's work runs on right now (resolved like the other agents': through the app's resolver, loaded on use). */
export async function mergeInference(services: AgentServices, experimentId: string, docs: Pick<AgentDocs, 'prompting' | 'policies'>): Promise<ActiveImageInference> {
  const experiment = await service.readExperiment(services, experimentId)
  if (!experiment) throw new Error('This experiment no longer exists.')
  const config = mergeInferenceConfig(experiment)
  if (services.resolveImageInference) return await services.resolveImageInference(config, docs)
  return (await import('~/server/image-inference/active')).resolveActiveImageInference(config, docs)
}

const oneLine = (value: string) => value.replace(/\s+/g, ' ').trim()

const promptLine = (experiment: MergeExperiment, at: number) => {
  const prompt = experiment.tests.prompts[at]
  return `${at + 1}. ${excerpt(prompt.prompt, 160)}${prompt.negative ? ` (negative: ${excerpt(prompt.negative, 60)})` : ''} · seed ${prompt.seed}`
}

/** "w 1024, h 1024, 8 steps, er_sde, cfg 1": the test setup in words (what is unset runs the engine's own). */
const setupWords = (setup: MergeExperiment['tests']['setup']) => [
  setup.width && setup.height ? `${setup.width}×${setup.height}` : '', setup.steps ? `${setup.steps} steps` : '', setup.sampler ?? '', setup.cfg !== null ? `cfg ${setup.cfg}` : '',
].filter(Boolean).join(', ')

/** How the finished renders stand: how many per candidate and their mean score; then the experiment's analyses, plots, optimizer runs and traced renders. */
function testLines(experiment: MergeExperiment, renders: readonly MergeRender[]): string {
  const lines: string[] = []
  for (const column of experiment.tests.columns) {
    const mine = renders.filter((item) => item.column.kind === column.kind && item.column.id === column.id && item.status === 'complete')
    const scored = mine.filter((item) => item.score !== null).map((item) => item.score!)
    lines.push(`- ${columnLabel(experiment, column)}: ${mine.length} of ${experiment.tests.prompts.length} rendered${scored.length ? `, rated ${mean(scored)}/10 on ${scored.length}` : ''}`)
  }
  const waiting = renders.filter((item) => item.status === 'queued' || item.status === 'running').length
  const traced = renders.filter((item) => item.trace?.status === 'complete')
  const tracing = renders.filter((item) => item.trace && (item.trace.status === 'queued' || item.trace.status === 'running')).length
  const analyses = experiment.analyses ?? []
  const plots = experiment.plots ?? []
  const optimizations = experiment.optimizations ?? []
  return [
    ...lines, ...(waiting ? [`${waiting} renders waiting or running`] : []),
    ...(traced.length || tracing ? [`Activation traces: ${traced.length} drawn${tracing ? `, ${tracing} running` : ''}${traced.some((item) => item.masks?.length) ? `; regions on ${traced.filter((item) => item.masks?.length).map((item) => `${item.id.slice(-8)} (${item.masks!.map((mask) => `"${mask.phrase}"`).join(', ')})`).join(', ')}` : ''}`] : []),
    ...(analyses.length ? ['Analyses:', ...analyses.map(analysisLine)] : []),
    ...(plots.length ? ['XY plots:', ...plots.map((plot) => plotLine(experiment, plot))] : []),
    ...(optimizations.length ? ['Optimizer runs:', ...optimizations.map(optimizationLine)] : []),
  ].join('\n')
}

export const mergeExpAgent: AgentProfileAdapter = {
  // the experiment's own changes (`/sysprompt`, `/tools`, rewritten sections), kept in its conversation document
  sessionOverrides: (services, subjectId) => readSubjectOverrides(services, 'merge-experiment', subjectId),
  saveSessionOverrides: (services, subjectId, next) => writeSubjectOverrides(services, 'merge-experiment', subjectId, next),
  // the experiment's own engine, on its base source
  imageInference: (services, subjectId, docs) => mergeInference(services, subjectId, docs),
  values: async (subject, services) => {
    const experiment = await service.readExperiment(services, subject.id)
    if (!experiment) throw new Error('This experiment no longer exists.')
    const [renders, residency] = await Promise.all([rendersOf({ services, ownerId: experiment.id }), residencyOf(services).catch(() => null)])
    const engine = experiment.engine ? engineRegistry(await services.catalog()).image.find((item) => item.id === experiment.engine)?.label ?? experiment.engine : null
    const form = experiment.saveForm
    return {
      experiment_name: experiment.name,
      kind: experiment.mergeKind === 'lora' ? 'merging LoRAs into one LoRA' : 'merging models',
      architecture: experiment.architecture ? MERGE_ARCHITECTURES[experiment.architecture].label : null,
      engine,
      sources: experiment.sources.map(sourceLine).join('\n') || null,
      recipe: recipeText(experiment),
      weights: weightsStateText(experiment),
      candidates: experiment.candidates.map((candidate) => candidateLine(experiment, candidate, renders, residency)).join('\n') || null,
      ram: residency?.available ? `${Math.round(residency.used / 1e8) / 10} of ${Math.round(residency.budget / 1e8) / 10} GB used, ${residency.entries.length} candidates resident` : residency ? 'the merge engine is not running (it starts when a merge needs it)' : null,
      prompts: experiment.tests.prompts.map((_, at) => promptLine(experiment, at)).join('\n') || null,
      setup: setupWords(experiment.tests.setup) || null,
      tests: testLines(experiment, renders) || null,
      save_form: form ? `Filled for ${experiment.candidates.find((item) => item.id === form.candidate)?.name ?? 'a candidate'}: "${oneLine(form.name)}"${form.version ? ` ${form.version}` : ''}, ${form.previews.length} previews` : null,
      status: statusWords(experiment.status),
    }
  },
}
