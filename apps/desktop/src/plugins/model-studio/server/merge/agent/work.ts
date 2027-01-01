import { uuidv7 } from '~/lib/ids'
import type { AgentServices } from '~/server/agents/services'
import { excerpt } from '~/server/agents/tools'
import type { ToolsetContext } from '~/server/agents/toolsets/types'
import { askVerdict, type Verdict } from '~/server/agents/judging'
import type {
  ComponentRecipe, MergeAnalysis, MergeAnalysisResult, MergeArchitectureId, MergeCandidate, MergeComponent, MergeExperiment, MergeOpNode, MergeOptimization, MergePlot, MergeRecipe, MergeRender,
  MergeResidency, MergeSource, MergeTestColumn, MergeTestPrompt, MergeWeights,
} from '../../../contracts/merge'
import { architectureView, type ArchitectureView } from '../../../domain/merge/architectures'
import { aggregateCompare, aggregateContribution, aggregateDecompose, suggestions } from '../../../domain/merge/analysis'
import { layoutSource, operationsOf } from '../../../domain/merge/graph'
import { weightsText } from '../../../domain/merge/matrix'
import { recipeSummary, validateRecipe } from '../../../domain/merge/recipe'
import * as service from './service'

/**
 * What the merge agent's tools and profile share: the experiment and its parts found by what the agent calls them, the
 * recipe's components and operations as the domain reads them, waiting for the merge engine's candidates, renders, analyses,
 * plots and traces, the judge, and the state as words. Every change goes through the merge service (server/merge/service.ts),
 * the same functions the page's server functions use, so the page and the agent always see one experiment. The service
 * functions take the agent services first and the API's input object second (client/merge/api.ts names, without the
 * Query/Merge suffixes).
 */

export const DOC = 'toolsets/model-merge'
/** The engine test renders run on when an experiment's architecture has none (a generic architecture has no test renders): its prompting only fills the guide. */
export const FALLBACK_ENGINE = 'krea2'

type Hold = Pick<ToolsetContext, 'services' | 'ownerId' | 'signal'>

export async function experimentOf(context: Pick<Hold, 'services' | 'ownerId'>): Promise<MergeExperiment> {
  const experiment = await service.readExperiment(context.services, context.ownerId)
  if (!experiment) throw new Error('This experiment no longer exists.')
  return experiment
}

export const rendersOf = (context: Pick<Hold, 'services' | 'ownerId'>): Promise<MergeRender[]> => service.readRenders(context.services, context.ownerId)
export const residencyOf = (services: AgentServices): Promise<MergeResidency> => service.readResidency(services)

// ---- Finding things by what the agent calls them ----

/** The source a letter, record id, name or part of a name means; throws with why not. */
export function findSource(experiment: MergeExperiment, ref: string): MergeSource {
  const wanted = ref.trim().toLowerCase()
  const found = experiment.sources.find((source) => source.id.toLowerCase() === wanted || source.record.toLowerCase() === wanted)
    ?? experiment.sources.find((source) => source.name.toLowerCase() === wanted)
  if (found) return found
  const partial = experiment.sources.filter((source) => `${source.name} ${source.file}`.toLowerCase().includes(wanted))
  if (partial.length === 1) return partial[0]
  throw new Error(partial.length > 1
    ? `"${ref}" matches ${partial.length} sources: ${partial.map((source) => `${source.id} (${source.name})`).join('; ')}. Use the letter.`
    : `This experiment has no source "${ref}". Its sources: ${experiment.sources.map((source) => `${source.id} = ${source.name}`).join('; ') || 'none yet (add_source)'}.`)
}

/** The candidate an id, name (v3), 8+ letters of an id, or `latest`/`last` means (the newest ready one for `ready`); throws with why not. */
export function findCandidate(experiment: MergeExperiment, ref: string): MergeCandidate {
  const wanted = ref.trim().toLowerCase()
  const list = experiment.candidates
  const found = wanted === 'latest' || wanted === 'last' ? list.at(-1)
    : wanted === 'ready' ? list.findLast((item) => item.status === 'ready')
    : list.find((item) => item.id.toLowerCase() === wanted) ?? list.find((item) => item.name.toLowerCase() === wanted)
      ?? (wanted.length >= 8 ? list.find((item) => item.id.toLowerCase().startsWith(wanted) || item.id.toLowerCase().endsWith(wanted)) : undefined)
  if (found) return found
  throw new Error(`This experiment has no candidate "${ref}". ${list.length ? `Its candidates: ${list.map((item) => item.name).join(', ')}.` : 'None has been merged yet: merge.'}`)
}

/** A test prompt by its number (from 1), id, or a part of its text. */
export function findPrompt(experiment: MergeExperiment, ref: string | number): MergeTestPrompt {
  const prompts = experiment.tests.prompts
  const text = String(ref).trim().toLowerCase()
  const found = (/^\d+$/.test(text) ? prompts[Number(text) - 1] : undefined) ?? prompts.find((item) => item.id.toLowerCase() === text)
    ?? prompts.find((item) => item.prompt.toLowerCase().includes(text))
  if (found) return found
  throw new Error(`There is no test prompt "${ref}". ${prompts.length ? `${prompts.length} prompts: 1 to ${prompts.length}.` : 'None is set yet: set_prompts.'}`)
}

/** A test column by what the agent calls it: a source letter (the source run as itself) or a candidate. */
export function findColumn(experiment: MergeExperiment, ref: string): MergeTestColumn {
  const wanted = ref.trim()
  const source = experiment.sources.find((item) => item.id.toLowerCase() === wanted.toLowerCase() && item.feeds === 'model')
  if (source) return { kind: 'source', id: source.id }
  return { kind: 'candidate', id: findCandidate(experiment, wanted).id }
}

export const sameColumn = (a: MergeTestColumn, b: MergeTestColumn) => a.kind === b.kind && a.id === b.id

export function columnLabel(experiment: MergeExperiment, column: MergeTestColumn): string {
  if (column.kind === 'source') {
    const source = experiment.sources.find((item) => item.id === column.id)
    return source ? `${source.id} (${source.name})` : column.id
  }
  return experiment.candidates.find((item) => item.id === column.id)?.name ?? column.id
}

/** The newest finished render of a prompt in a column. */
export const renderFor = (renders: readonly MergeRender[], experiment: MergeExperiment, column: MergeTestColumn, prompt: MergeTestPrompt): MergeRender | undefined =>
  renders.findLast((item) => sameColumn(item.column, column) && item.prompt === prompt.prompt && item.seed === prompt.seed && item.status === 'complete')
  ?? renders.findLast((item) => sameColumn(item.column, column) && item.prompt === prompt.prompt && item.status === 'complete')

/** A render by its id (8+ letters of either end), or `latest`. */
export function findRender(renders: readonly MergeRender[], ref: string): MergeRender {
  const wanted = ref.trim().toLowerCase()
  const found = wanted === 'latest' || wanted === 'last' ? renders.findLast((item) => item.status === 'complete')
    : renders.find((item) => item.id.toLowerCase() === wanted)
      ?? (wanted.length >= 8 ? renders.find((item) => item.id.toLowerCase().startsWith(wanted) || item.id.toLowerCase().endsWith(wanted)) : undefined)
  if (!found) throw new Error(`There is no render "${ref}" in this experiment. look with candidate and prompt finds one.`)
  return found
}

/** An analysis, plot or optimizer run by its id (8+ letters of either end), its name, or `latest`. */
function findRun<T extends { id: string; name: string }>(list: readonly T[], ref: string, what: string): T {
  const wanted = ref.trim().toLowerCase()
  const found = wanted === 'latest' || wanted === 'last' ? list.at(-1)
    : list.find((item) => item.id.toLowerCase() === wanted) ?? list.find((item) => item.name.toLowerCase() === wanted)
      ?? (wanted.length >= 6 ? list.find((item) => item.id.toLowerCase().startsWith(wanted) || item.id.toLowerCase().endsWith(wanted)) : undefined)
  if (found) return found
  throw new Error(`This experiment has no ${what} "${ref}". ${list.length ? `Its ${what}s: ${list.map((item) => item.name).join(', ')}.` : `None has been made yet.`}`)
}
export const findAnalysis = (experiment: MergeExperiment, ref: string): MergeAnalysis => findRun(experiment.analyses ?? [], ref, 'analysis')
export const findPlot = (experiment: MergeExperiment, ref: string): MergePlot => findRun(experiment.plots ?? [], ref, 'plot')
export const findOptimization = (experiment: MergeExperiment, ref: string): MergeOptimization => findRun(experiment.optimizations ?? [], ref, 'optimizer run')

// ---- The recipe's components and operations ----

export const COMPONENT_SLOT = { model: 'model', text_encoder: 'textEncoder', vae: 'vae' } as const satisfies Record<MergeComponent, keyof MergeRecipe>

export function recipeOf(experiment: MergeExperiment): MergeRecipe {
  if (!experiment.recipe || !experiment.architecture) throw new Error('This experiment has no recipe yet: add_source first (the first source sets the architecture).')
  return experiment.recipe
}

export const withComponent = (recipe: MergeRecipe, component: MergeComponent, value: ComponentRecipe): MergeRecipe => ({ ...recipe, [COMPONENT_SLOT[component]]: value })

/**
 * The operation a call means in a merged component: the named one, else the graph's output (a plain merge has one, n1).
 * Throws when the component is not merged (it is the engine's, or kept from a source) or the operation does not exist.
 */
export function operationIn(recipe: MergeRecipe, component: MergeComponent, node?: string): { value: Extract<ComponentRecipe, { mode: 'merge' | 'graph' }>; op: MergeOpNode; ops: MergeOpNode[] } {
  const value = recipe[COMPONENT_SLOT[component]]
  if (value.mode !== 'merge' && value.mode !== 'graph') throw new Error(`The ${component.replace('_', ' ')} is ${value.mode === 'keep' ? `kept from source ${value.source}` : "the engine's own"}, not merged: set_component(component="${component}", mode="merge") first.`)
  const ops = operationsOf(value)
  const wanted = node?.trim().toLowerCase()
  const id = wanted ?? (value.mode === 'graph' ? value.output : ops[0]?.id)
  const op = ops.find((item) => item.id.toLowerCase() === id?.toLowerCase())
  if (!op) throw new Error(`There is no operation "${node}" in the ${component.replace('_', ' ')} recipe. Its operations: ${ops.map((item) => item.id).join(', ') || 'none'}.`)
  return { value, op, ops }
}

/** Whether `node` is `target` or reads it through its base or inputs (a connection from `target` into `node` would close a cycle). */
export function dependsOn(ops: readonly MergeOpNode[], node: string, target: string, seen = new Set<string>()): boolean {
  if (node === target) return true
  if (seen.has(node)) return false
  seen.add(node)
  const op = ops.find((item) => item.id === node)
  if (!op) return false
  return [op.base, ...op.inputs.map((input) => input.ref)].some((ref) => ref !== null && dependsOn(ops, ref, target, seen))
}

/**
 * What an agent's name for an input means in a merged component: another operation's id (n2), or a source letter, name or
 * record that feeds the component. `self` is the operation being edited: it cannot read itself or anything that reads it.
 */
export function resolveRef(experiment: MergeExperiment, value: ComponentRecipe, component: MergeComponent, ref: string, self?: string): string {
  const wanted = ref.trim()
  const ops = operationsOf(value)
  const op = ops.find((item) => item.id.toLowerCase() === wanted.toLowerCase())
  if (op) {
    if (self && dependsOn(ops, op.id, self)) throw new Error(`${op.id} ${op.id === self ? 'is the operation itself' : `reads ${self}`}: that connection would close a cycle.`)
    return op.id
  }
  const source = findSource(experiment, wanted)
  if (source.feeds !== component) throw new Error(`${source.id} (${source.name}) feeds the ${source.feeds.replace('_', ' ')}, not the ${component.replace('_', ' ')}.`)
  return source.id
}

/** The source id whose tensors lay out the model component (a kept source, a merge's base or first input, a graph's layout source). */
export function baseSourceId(component: ComponentRecipe): string | undefined {
  if (component.mode === 'keep') return component.source
  if (component.mode === 'merge') return component.base ?? component.inputs[0]?.source
  if (component.mode === 'graph') return layoutSource(component) ?? undefined
  return undefined
}

export const viewOf = (experiment: MergeExperiment, component: MergeComponent): ArchitectureView =>
  architectureView(experiment.architecture as MergeArchitectureId, component, experiment.blocks[component] ?? [])

/** The sources that feed a component, in letter order. */
export const feeding = (experiment: MergeExperiment, component: MergeComponent) => experiment.sources.filter((source) => source.feeds === component)

/** The weights the State and the weight tools talk about: a LoRA merge's, else the component's output operation's. */
export function weightsOf(_experiment: MergeExperiment, recipe: MergeRecipe, component: MergeComponent): MergeWeights | null {
  if (recipe.kind === 'lora') return recipe.lora?.weights ?? null
  const value = recipe[COMPONENT_SLOT[component]]
  if (value.mode !== 'merge' && value.mode !== 'graph') return null
  const ops = operationsOf(value)
  return (ops.find((item) => item.id === (value.mode === 'graph' ? value.output : ops[0]?.id)) ?? ops[0])?.weights ?? null
}

/** A weights map in words, with its regex rules after the grid. */
export function weightsWords(view: ArchitectureView, weights: MergeWeights): string {
  const rules = weights.rules ?? []
  return `${weightsText(view, weights)}${rules.length ? `\nRules (first match wins, before the grid): ${rules.map(([pattern, alpha]) => `${pattern} = ${alpha}`).join('; ')}` : ''}`
}

// ---- Service calls and waiting ----

const sleep = (ms: number, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  if (signal.aborted) return reject(signal.reason)
  const timer = setTimeout(() => { signal.removeEventListener('abort', stop); resolve() }, ms)
  const stop = () => { clearTimeout(timer); reject(signal.reason) }
  signal.addEventListener('abort', stop, { once: true })
})

/** Reads the experiment until `done` says so; stopping the turn stops the wait, `limitMs` ends it with an error. */
async function until(context: Hold, done: (experiment: MergeExperiment, renders: MergeRender[]) => boolean, everyMs = 2000, limitMs?: number): Promise<{ experiment: MergeExperiment; renders: MergeRender[] }> {
  const started = Date.now()
  for (;;) {
    context.signal.throwIfAborted()
    const [experiment, renders] = await Promise.all([experimentOf(context), rendersOf(context)])
    if (done(experiment, renders)) return { experiment, renders }
    if (limitMs !== undefined && Date.now() - started > limitMs) throw new Error('This did not finish in time; it may still be running. Look at the experiment again before asking for it twice.')
    await sleep(everyMs, context.signal)
  }
}

/** Waits until the candidates are merged (or failed or cancelled); returns them as they stand. */
export async function settleCandidates(context: Hold, ids: readonly string[]): Promise<MergeCandidate[]> {
  const { experiment } = await until(context, (current) => ids.every((id) => {
    const status = current.candidates.find((item) => item.id === id)?.status
    return !status || (status !== 'queued' && status !== 'merging')
  }))
  return ids.map((id) => experiment.candidates.find((item) => item.id === id)).filter((item): item is MergeCandidate => Boolean(item))
}

/** Waits until the renders are finished (complete, failed or cancelled); returns them as they stand. */
export async function settleRenders(context: Hold, ids: readonly string[]): Promise<MergeRender[]> {
  const { renders } = await until(context, (_, current) => ids.every((id) => {
    const status = current.find((item) => item.id === id)?.status
    return !status || (status !== 'queued' && status !== 'running')
  }))
  return ids.map((id) => renders.find((item) => item.id === id)).filter((item): item is MergeRender => Boolean(item))
}

/** Waits until the analysis has run (complete, failed or cancelled); returns it as it stands. */
export async function settleAnalysis(context: Hold, id: string): Promise<MergeAnalysis | undefined> {
  const { experiment } = await until(context, (current) => {
    const status = current.analyses?.find((item) => item.id === id)?.status
    return !status || (status !== 'queued' && status !== 'running')
  })
  return experiment.analyses?.find((item) => item.id === id)
}

/** Waits until a plot has settled: its status is no longer running and every cell's candidate and renders are done. */
export async function settlePlot(context: Hold, id: string): Promise<{ plot: MergePlot | undefined; experiment: MergeExperiment; renders: MergeRender[] }> {
  const { experiment, renders } = await until(context, (current, all) => {
    const plot = current.plots?.find((item) => item.id === id)
    if (!plot) return true
    if (plot.status === 'running') return false
    return plot.cells.every((cell) => {
      const candidate = current.candidates.find((item) => item.id === cell.candidate)
      return !candidate || (candidate.status !== 'queued' && candidate.status !== 'merging')
    }) && !all.some((item) => item.column.kind === 'candidate' && plot.cells.some((cell) => cell.candidate === item.column.id) && (item.status === 'queued' || item.status === 'running'))
  }, 3000)
  return { plot: experiment.plots?.find((item) => item.id === id), experiment, renders }
}

/** Waits until an optimizer run is over (it is no longer running or stopping). */
export async function settleOptimization(context: Hold, id: string): Promise<MergeOptimization | undefined> {
  const { experiment } = await until(context, (current) => {
    const status = current.optimizations?.find((item) => item.id === id)?.status
    return !status || (status !== 'running' && status !== 'stopping')
  }, 4000)
  return experiment.optimizations?.find((item) => item.id === id)
}

/** Waits until the experiment has no trace or segmentation queued or running; returns the render as it stands. */
export async function settleTraces(context: Hold, id: string): Promise<MergeRender | undefined> {
  await service.idleTraces(context.services, { id: context.ownerId, ms: 30 * 60_000, signal: context.signal })
  context.signal.throwIfAborted()
  return (await rendersOf(context)).find((item) => item.id === id)
}

/** Stops the given renders if the turn is stopped before they finish. */
export function cancelOnAbort(context: Hold, ids: readonly string[]): void {
  context.signal.addEventListener('abort', () => { for (const render of ids) void service.cancelRender(context.services, { id: context.ownerId, render }).catch(() => {}) }, { once: true })
}

/** The candidates a merge or sweep made: the ones in the experiment now that were not there before. */
export const newCandidates = (before: MergeExperiment, after: MergeExperiment) => after.candidates.filter((item) => !before.candidates.some((old) => old.id === item.id))
export const newRenders = (before: readonly MergeRender[], after: readonly MergeRender[]) => after.filter((item) => !before.some((old) => old.id === item.id))

export const freshSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] % 2_147_483_647
export const newPrompt = (prompt: string, negative = '', seed?: number): MergeTestPrompt => ({ id: uuidv7(), prompt, negative, seed: seed ?? freshSeed() })

// ---- The judge ----

/** One render judged against its prompt (or a rubric); the rater never sees which candidate made it. */
export async function rateRender(context: ToolsetContext, render: MergeRender, goal: string): Promise<Verdict> {
  const png = await service.renderPicture(context.services, { id: context.ownerId, render: render.id })
  if (!png) throw new Error('That render has no picture to judge.')
  const size = render.parameters && typeof render.parameters.width === 'number' && typeof render.parameters.height === 'number' ? `${render.parameters.width}×${render.parameters.height}` : ''
  const negative = typeof render.parameters?.negative === 'string' ? render.parameters.negative : ''
  const values = { goal, prompt: render.prompt, negative, size }
  return await askVerdict(context, { label: 'Rating a test picture', system: context.docs.render(DOC, 'Rate', values), prompt: context.docs.render(DOC, 'Rate request', values), png })
}

// ---- Numbers as words ----

const gb = (bytes: number) => `${Math.round(bytes / 1e8) / 10} GB`
const round1 = (value: number) => Math.round(value * 10) / 10
export const n2 = (value: number) => Math.round(value * 100) / 100
export const n3 = (value: number) => Math.round(value * 1000) / 1000
export const mean = (values: readonly number[]) => values.length ? round1(values.reduce((sum, value) => sum + value, 0) / values.length) : 0

/** One band's or block's numbers per member: "B 0.31, C 0.12". */
const perMember = (values: Record<string, number> | undefined, members: readonly string[]) =>
  members.filter((member) => values?.[member] !== undefined).map((member) => `${member} ${n2(values![member])}`).join(', ')

// ---- Analyses in words ----

/** The blocks of a band, or all of them in the architecture's order. */
const blocksOf = (view: ArchitectureView, band?: string) => {
  const found = band ? view.bands.find((item) => item.id === band || item.label.toLowerCase() === band.toLowerCase()) : undefined
  if (band && !found) throw new Error(`"${band}" is not a band of this component. Its bands: ${view.bands.map((item) => item.id).join(', ')}.`)
  return found ? view.blocks.filter((block) => found.blocks.includes(block.id)) : view.blocks
}

/**
 * A finished analysis in the words an expert would use: whole-model numbers, then the bands, then where the differences sit,
 * and the data-based suggestions of the domain. `detail` 'blocks' lists every block (of one `band` when given).
 */
export function analysisWords(experiment: MergeExperiment, analysis: MergeAnalysis, result: MergeAnalysisResult, detail: 'bands' | 'blocks', band?: string): { lines: string[]; suggestions: string[] } {
  const view = viewOf(experiment, analysis.spec.component)
  const lines: string[] = []
  const tips = suggestions(result, view, experiment.sources).slice(0, 5).map((item) => `${item.title}: ${item.detail}`)
  const sampled = `sampled ${Math.round(result.sample * 100)}% of each tensor in ${Math.round(result.seconds)} s`
  if (result.kind === 'compare') {
    const aggregate = aggregateCompare(result, view)
    const others = result.members.filter((member) => member !== result.anchor)
    lines.push(`Compare ${result.members.join(', ')} against ${result.anchor}${result.base ? `, task vectors from base ${result.base}` : ''} (${result.keys.length} tensors, ${sampled}). rel is ‖S − ${result.anchor}‖ / ‖${result.anchor}‖ (0 identical), cos the cosine of the weights.`)
    for (const [pair, stats] of Object.entries(result.pairs)) {
      lines.push(`Whole model ${pair.replace('|', ' vs ')}: cos ${n3(stats.cos)}, rel ${n3(stats.rel)}${stats.tcos !== undefined ? `, task-vector cos ${n3(stats.tcos)} (1 = same direction, 0 = unrelated, negative = opposed)` : ''}`)
    }
    for (const item of view.bands) {
      const stats = aggregate.bands[item.id]
      if (!stats) continue
      lines.push(`${item.label} (${item.blocks.length} blocks): rel ${perMember(stats.rel, others)}${stats.tnorm ? `; task size ${perMember(stats.tnorm, result.members)}` : ''}${stats.conflict !== undefined ? `; sign conflict ${Math.round(stats.conflict * 100)}%` : ''}`)
    }
    for (const member of others) {
      const ranked = view.blocks.filter((block) => aggregate.blocks[block.id]?.rel[member] !== undefined).sort((a, b) => aggregate.blocks[b.id].rel[member] - aggregate.blocks[a.id].rel[member])
      if (ranked.length) lines.push(`${member} differs from ${result.anchor} most at ${ranked.slice(0, 4).map((block) => `${block.id} (${n2(aggregate.blocks[block.id].rel[member])})`).join(', ')}; least at ${ranked.slice(-2).map((block) => `${block.id} (${n2(aggregate.blocks[block.id].rel[member])})`).join(', ')}`)
    }
    if (result.base) {
      const conflicts = view.blocks.filter((block) => aggregate.blocks[block.id]?.conflict !== undefined).sort((a, b) => aggregate.blocks[b.id].conflict! - aggregate.blocks[a.id].conflict!)
      if (conflicts.length) lines.push(`Most sign conflict (where consensus methods trim or vote): ${conflicts.slice(0, 4).map((block) => `${block.id} ${Math.round(aggregate.blocks[block.id].conflict! * 100)}%`).join(', ')}`)
    }
    if (detail === 'blocks') {
      for (const block of blocksOf(view, band).slice(0, 80)) {
        const stats = aggregate.blocks[block.id]
        if (stats) lines.push(`${block.id}: rel ${perMember(stats.rel, others)}; cos ${perMember(stats.cos, others)}${stats.conflict !== undefined ? `; conflict ${Math.round(stats.conflict * 100)}%` : ''}`)
      }
    }
  } else if (result.kind === 'decompose') {
    const aggregate = aggregateDecompose(result, view)
    lines.push(`Decompose ${result.target} = ${result.base} + Σ c·(parent − ${result.base}) over ${result.parents.join(', ')} (${result.keys.length} tensors, ${sampled}). R² is the share of the target's change from the base that the parents explain.`)
    lines.push(`Overall: ${result.parents.map((parent) => `${parent} × ${n2(result.overall.coef[parent] ?? 0)}`).join(', ')}; R²${n2(result.overall.r2)}${result.overall.r2 < 0.8 ? ' (low: the target is not a plain mix of these parents; another parent, a non-linear method such as slerp, TIES or DARE, or training after the merge)' : ''}`)
    for (const item of view.bands) {
      const stats = aggregate.bands[item.id]
      if (stats) lines.push(`${item.label}: ${perMember(stats.coef, result.parents)}; R² ${n2(stats.r2)}`)
    }
    if (detail === 'blocks') {
      for (const block of blocksOf(view, band).slice(0, 80)) {
        const stats = aggregate.blocks[block.id]
        if (stats) lines.push(`${block.id}: ${perMember(stats.coef, result.parents)}; R² ${n2(stats.r2)}`)
      }
    }
  } else {
    const aggregate = aggregateContribution(result, view)
    lines.push(`Contribution of candidate ${result.candidate} against ${result.members.join(', ')} (${result.keys.length} tensors, ${sampled}). rel is how far the candidate is from each source (the smallest is the closest).`)
    // consecutive blocks with the same closest source read as one run
    const runs: { from: string; to: string; closest: string }[] = []
    for (const block of view.blocks) {
      const closest = aggregate.blocks[block.id]?.closest
      if (!closest) continue
      const last = runs.at(-1)
      if (last && last.closest === closest) last.to = block.id
      else runs.push({ from: block.id, to: block.id, closest })
    }
    if (runs.length) lines.push(`Closest source by block: ${runs.map((run) => `${run.from === run.to ? run.from : `${run.from} … ${run.to}`} → ${run.closest}`).join('; ')}`)
    for (const item of view.bands) {
      const stats = aggregate.bands[item.id]
      if (stats) lines.push(`${item.label}: rel ${perMember(stats.rel, result.members)}; closest ${stats.closest}`)
    }
    if (detail === 'blocks') {
      for (const block of blocksOf(view, band).slice(0, 80)) {
        const stats = aggregate.blocks[block.id]
        if (stats) lines.push(`${block.id}: rel ${perMember(stats.rel, result.members)}; closest ${stats.closest}`)
      }
    }
  }
  return { lines, suggestions: tips }
}

/** "- Compare A·B (3f2a9c1e) · complete": one analysis in the State. */
export function analysisLine(analysis: MergeAnalysis): string {
  const spec = analysis.spec
  const what = spec.kind === 'compare' ? spec.members.join('·') : spec.kind === 'decompose' ? `${spec.target} from ${spec.parents.join('·')}` : `${spec.candidate} vs ${spec.members.join('·')}`
  const progress = analysis.status === 'running' && analysis.progress ? ` ${analysis.progress.value}/${analysis.progress.max}` : ''
  return `- ${analysis.name} (${analysis.id.slice(-8)}) · ${spec.kind} ${what} · ${analysis.status}${progress}${analysis.error ? ` · ${excerpt(analysis.error, 100)}` : ''}`
}

export function plotLine(experiment: MergeExperiment, plot: MergePlot): string {
  const done = plot.cells.filter((cell) => experiment.candidates.find((item) => item.id === cell.candidate)?.status === 'ready').length
  return `- ${plot.name} (${plot.id.slice(-8)}) · ${plot.status} · x ${plot.x.label}${plot.y ? `, y ${plot.y.label}` : ''} · ${done} of ${plot.cells.length} cells merged`
}

export function optimizationLine(optimization: MergeOptimization): string {
  const scored = optimization.trials.filter((trial) => trial.score !== null)
  const best = optimization.trials.find((trial) => trial.candidate === optimization.best)
  return `- ${optimization.name} (${optimization.id.slice(-8)}) · ${optimization.status} · "${excerpt(optimization.goal, 80)}" · ${scored.length} of ${optimization.budget} trials scored${best?.score != null ? `, best ${best.score}/10` : ''}`
}

// ---- State as words ----

/** "v3 · ready · in RAM (11.2 GB) · TIES k 0.2 · A base + B · rated 6.4/10 on 3": one candidate in the State. */
export function candidateLine(experiment: MergeExperiment, candidate: MergeCandidate, renders: readonly MergeRender[], residency: MergeResidency | null): string {
  const resident = residency?.entries.find((entry) => entry.experiment === experiment.id && entry.candidate === candidate.id)
  const scores = renders.filter((item) => item.column.kind === 'candidate' && item.column.id === candidate.id && item.score !== null).map((item) => item.score!)
  const ram = candidate.status !== 'ready' ? '' : resident ? ` · in RAM (${gb(resident.bytes)}${resident.preview === 'int8' ? ', fast INT8 copy' : ''})` : ' · dropped from RAM (merges again on use)'
  const saved = candidate.saved ? ` · saved by the user as ${candidate.saved.records.map((item) => item.name).join(', ')}` : ''
  const progress = candidate.status === 'merging' && candidate.progress ? ` ${candidate.progress.stage} ${candidate.progress.value}/${candidate.progress.max}` : ''
  const error = candidate.error ? ` · ${excerpt(candidate.error, 120)}` : ''
  const parent = candidate.parent ? experiment.candidates.find((item) => item.id === candidate.parent)?.name : undefined
  const lineage = `${parent ? ` · from ${parent}` : ''}${candidate.origin && candidate.origin !== 'manual' ? ` · made by ${candidate.origin}` : ''}`
  const traced = renders.some((item) => item.column.kind === 'candidate' && item.column.id === candidate.id && item.trace?.status === 'complete') ? ' · traced' : ''
  return `- ${candidate.name} (${candidate.id}) · ${candidate.status}${progress}${ram}${saved}${candidate.sweep ? ` · sweep ${candidate.sweep.label}` : ''}${lineage} · ${recipeSummary(candidate.recipe, experiment.sources)}`
    + `${scores.length ? ` · rated ${mean(scores)}/10 on ${scores.length}` : ''}${traced}${error}`
}

export const sourceLine = (source: MergeSource) =>
  `- ${source.id} = ${source.name}${source.version ? ` ${source.version}` : ''} · ${source.feeds === 'lora' ? 'LoRA' : source.feeds.replace('_', ' ')} · ${source.family ?? 'unknown family'} · ${source.precision ?? 'unknown precision'}${source.quantized ? ` (${source.quantized}, dequantized on the fly)` : ''}`
  + `${source.triggerWords.length ? ` · trigger words: ${source.triggerWords.join(', ')}` : ''}${source.mergedFrom ? ` · already a merge of ${source.mergedFrom.join(', ')}` : ''}`

/** "n1 weighted_sum: A×1, B×1": one operation of a graph, with its base, input curves, rules and whether it is the result. */
function operationLine(op: MergeOpNode, output: boolean): string {
  const params = Object.entries(op.params).map(([name, value]) => `${name} ${value}`).join(', ')
  const inputs = op.inputs.map((input) => `${input.ref}×${input.weight}${input.weights ? ' (own curve)' : ''}`).join(', ')
  const rules = op.weights.rules?.length ? ` · ${op.weights.rules.length} rules` : ''
  return `- ${op.id}${op.label ? ` "${op.label}"` : ''}: ${op.method}${params ? ` (${params})` : ''}${op.base ? `, base ${op.base}` : ''}, inputs ${inputs || 'none'}, default α ${n2(op.weights.default)}${rules}${output ? ' [result]' : ''}`
}

/** The recipe in the State: its one-line summary, a graph's operations, and what is still wrong with it. */
export function recipeText(experiment: MergeExperiment): string | null {
  const recipe = experiment.recipe
  if (!recipe || !experiment.architecture) return null
  const lines = [recipeSummary(recipe, experiment.sources)]
  for (const component of ['model', 'text_encoder', 'vae'] as const) {
    const value = recipe[COMPONENT_SLOT[component]]
    if (value.mode === 'graph') {
      lines.push(`${component.replace('_', ' ')} graph (${value.nodes.length} operations):`)
      for (const op of value.nodes) lines.push(operationLine(op, op.id === value.output))
    }
  }
  const problems = validateRecipe(experiment, recipe)
  if (problems.length) lines.push(`Problems: ${problems.join('; ')}`)
  return lines.join('\n')
}

export function statusWords(status: MergeExperiment['status']): string | null {
  if (!status) return null
  return `${status.goal}${status.steps.length ? `: ${status.steps.map((step, index) => `${index + 1}. [${step.done ? 'x' : ' '}] ${step.text}`).join('; ')}` : ''}`
}

/** The model component's weights (or the LoRA merge's) in the State, by band: what the recipe does where. */
export function weightsStateText(experiment: MergeExperiment): string | null {
  const recipe = experiment.recipe
  if (!recipe || !experiment.architecture) return null
  const weights = weightsOf(experiment, recipe, 'model')
  if (!weights) return null
  const value = recipe.model
  const head = value.mode === 'graph' ? `Result operation ${value.output} (set_weights with node reads or changes another):\n` : ''
  return `${head}${weightsWords(viewOf(experiment, 'model'), weights)}`
}
