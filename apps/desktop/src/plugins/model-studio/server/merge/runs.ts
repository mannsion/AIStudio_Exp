import { uuidv7 } from '~/lib/ids'
import { effectiveProvider, effectiveProviderSettings } from '~/lib/providers'
import { getProviderApiKey } from '~/server/api-keys'
import { aiProxy } from '~/server/ai-proxy/client'
import { createAgentTurnClient } from '~/server/agents/conductor'
import { pictureForModel } from '~/server/agents/model-picture'
import { readCatalog } from '~/server/catalog/store'
import { defaultImageRunDeps } from '~/server/image-runs/runner'
import { processSingleton } from '~/server/process-singleton'
import { readPolicies } from '~/server/policies/store'
import { readSettings } from '~/server/settings-store'
import type { MergeCandidate, MergeExperiment, MergeOptimization, MergeOptimizeDimension, MergePlot, MergeRecipe, MergeRender, MergeAxis } from '../../contracts/merge'
import { architectureView } from '../../domain/merge/architectures'
import { planPlot } from '../../domain/merge/axes'
import { applyDimensions, bestTrial, proposeTrials, rounds, startValues } from '../../domain/merge/optimizer'
import { validateRecipe } from '../../domain/merge/recipe'
import type { MergeBackend } from '../context'
import { dropCandidates, rateRender, renderTests, updateRecipe } from './service'

/**
 * XY plots and the judge-scored optimizer of Merge Exp. Both are background loops that queue ordinary candidates and
 * renders through the same service functions the page uses (merge/service.ts), one cell or trial at a time so the engine's
 * RAM holds only the few in use. A loop starts inside the request that asked for it (it keeps that request's workspace) and
 * runs after the request returned; the work it queues is the merge queue's (jobs.ts), so stop/cancel go through the queue
 * too. A run an app restart left `running` has no loop any more: `reconcileRuns` reads it as cancelled.
 */

type Live = { controllers: Map<string, AbortController>; optimizing: Map<string, string> }
const live = processSingleton('model-studio.merge.runs', (): Live => ({ controllers: new Map(), optimizing: new Map() }))

/** How many cells' candidates a plot keeps in RAM behind the one it is working on. */
const PLOT_RESIDENT = 2
/** The longest a wait sleeps before it looks again, when no queue event woke it. */
const LOOK_MS = 4000

const policiesOf = async () => (await readPolicies()).studio.merge
const limitOf = (policy: object, name: string, fallback: number) => {
  const value = (policy as Record<string, unknown>)[name]
  return typeof value === 'number' ? value : fallback
}
const workspaceId = () => defaultImageRunDeps.workspaceId()
const key = (kind: 'plot' | 'optimization', experimentId: string, id: string) => `${kind}:${experimentId}:${id}`

const requireExperiment = async (merge: MergeBackend, id: string): Promise<MergeExperiment> => {
  const experiment = await merge.store.experiment(id)
  if (!experiment) throw new Error('This experiment no longer exists.')
  return experiment
}

const modelView = (experiment: MergeExperiment) => {
  if (!experiment.architecture) throw new Error('Add a model source first: the architecture comes from it.')
  return architectureView(experiment.architecture, 'model', experiment.blocks.model ?? [])
}

/** The recipe a run starts from: a candidate's, else the working recipe as it is now. */
function baseRecipe(experiment: MergeExperiment, base: string | null): MergeRecipe {
  const recipe = base ? experiment.candidates.find((candidate) => candidate.id === base)?.recipe : experiment.recipe
  if (!recipe) throw new Error(base ? 'The base candidate no longer exists.' : 'There is no recipe yet: add a model source first.')
  const problems = validateRecipe(experiment, recipe)
  if (problems.length) throw new Error(`The recipe is not ready: ${problems.join(' ')}`)
  return recipe
}

/** Prompt ids of the experiment (all of them when none are named). */
function promptIds(experiment: MergeExperiment, wanted: string[]): string[] {
  const known = new Set(experiment.tests.prompts.map((prompt) => prompt.id))
  const ids = wanted.length ? wanted : [...known]
  if (!ids.length) throw new Error('Write at least one test prompt first.')
  if (ids.some((id) => !known.has(id))) throw new Error('A prompt to render is no longer in this experiment.')
  return ids
}

const terminalCandidate = new Set<string>(['ready', 'failed', 'cancelled'])
const terminalRender = new Set<string>(['complete', 'failed', 'cancelled'])

/** Waits until `done` holds, looking again on every queue event of the experiment; false when `signal` stops it first. */
async function until(merge: MergeBackend, experimentId: string, done: () => Promise<boolean>, signal?: AbortSignal): Promise<boolean> {
  let woken = false
  let wake: (() => void) | null = null
  const off = merge.jobs.watch(experimentId, () => { woken = true; wake?.() })
  try {
    for (;;) {
      woken = false
      if (await done()) return true
      if (signal?.aborted) return false
      if (woken) continue
      await new Promise<void>((resolve) => {
        const timer = setTimeout(finish, LOOK_MS)
        function finish() { clearTimeout(timer); signal?.removeEventListener('abort', finish); wake = null; resolve() }
        wake = finish
        signal?.addEventListener('abort', finish, { once: true })
      })
    }
  } finally {
    off()
  }
}

const candidateDone = (merge: MergeBackend, experimentId: string, candidateId: string) => async () => {
  const candidate = (await merge.store.experiment(experimentId))?.candidates.find((item) => item.id === candidateId)
  return !candidate || terminalCandidate.has(candidate.status)
}

const rendersDone = (merge: MergeBackend, experimentId: string, renderIds: string[]) => async () => {
  const renders = await merge.store.renders(experimentId)
  return renderIds.every((id) => {
    const render = renders.find((item) => item.id === id)
    return !render || terminalRender.has(render.status)
  })
}

/** Adds a candidate made from a recipe by a run and queues its merge. */
async function addCandidate(merge: MergeBackend, experimentId: string, recipe: MergeRecipe, name: string, parent: string | null, origin: 'plot' | 'optimizer'): Promise<MergeCandidate> {
  const policy = await policiesOf()
  const candidate: MergeCandidate = {
    id: uuidv7(), name, recipe: structuredClone(recipe), createdAt: Date.now(), status: 'queued', progress: null, error: null, report: null, saved: null, sweep: null, note: '', parent, origin,
  }
  await merge.store.updateExperiment(experimentId, (experiment) => {
    if (experiment.candidates.length >= policy.candidatesMax) throw new Error(`An experiment holds at most ${policy.candidatesMax} candidates. Delete some first.`)
    return { ...experiment, candidates: [...experiment.candidates, candidate] }
  })
  await merge.jobs.mergeCandidate(experimentId, candidate.id)
  return candidate
}

/** Marks runs a restart left running as cancelled (their loops are gone). The page's and the agent's readers call it before showing an experiment. */
export async function reconcileRuns(merge: MergeBackend, input: { id: string }): Promise<void> {
  const experiment = await merge.store.experiment(input.id)
  if (!experiment) return
  const stalePlots = (experiment.plots ?? []).filter((plot) => plot.status === 'running' && !live.controllers.has(key('plot', input.id, plot.id)))
  const staleRuns = (experiment.optimizations ?? []).filter((run) => (run.status === 'running' || run.status === 'stopping') && !live.controllers.has(key('optimization', input.id, run.id)))
  if (!stalePlots.length && !staleRuns.length) return
  await merge.store.updateExperiment(input.id, (current) => ({
    ...current,
    plots: current.plots?.map((plot) => stalePlots.some((stale) => stale.id === plot.id) ? { ...plot, status: 'cancelled' as const } : plot),
    optimizations: current.optimizations?.map((run) => staleRuns.some((stale) => stale.id === run.id)
      ? { ...run, status: 'cancelled' as const, trials: run.trials.map((trial) => trial.status === 'done' || trial.status === 'failed' ? trial : { ...trial, status: 'failed' as const, note: 'The app restarted before this trial finished.' }) }
      : run),
  }))
}

// ---- XY plots -----------------------------------------------------------------------------

export type StartPlotInput = { id: string; name: string; base: string | null; x: MergeAxis; y: MergeAxis | null; prompts: string[] }

const patchPlot = async (merge: MergeBackend, experimentId: string, plotId: string, change: (plot: MergePlot) => MergePlot): Promise<MergePlot | null> => {
  let found: MergePlot | null = null
  await merge.store.updateExperiment(experimentId, (experiment) => ({
    ...experiment,
    plots: experiment.plots?.map((plot) => plot.id === plotId ? (found = change(plot)) : plot),
  }))
  return found
}

/** One cell at a time, row by row: its candidate, its merge, its renders, then the next; older cells leave the engine's RAM. */
async function drivePlot(merge: MergeBackend, experimentId: string, plot: MergePlot, cells: ReturnType<typeof planPlot>, prompts: string[], signal: AbortSignal): Promise<void> {
  const made: string[] = []
  try {
    for (const cell of cells) {
      if (signal.aborted) break
      const name = plot.y ? `XY ${cell.x + 1}·${cell.y + 1}` : `XY ${cell.x + 1}`
      const candidate = await addCandidate(merge, experimentId, cell.recipe, name, plot.base, 'plot')
      made.push(candidate.id)
      await patchPlot(merge, experimentId, plot.id, (current) => ({ ...current, cells: [...current.cells, { x: cell.x, y: cell.y, candidate: candidate.id }] }))
      const { renders } = await renderTests(merge, { id: experimentId, columns: [{ kind: 'candidate', id: candidate.id }], prompts })
      const settled = await until(merge, experimentId, async () => await candidateDone(merge, experimentId, candidate.id)() && await rendersDone(merge, experimentId, renders.map((render) => render.id))(), signal)
      if (!settled) break
      const behind = made.slice(0, -PLOT_RESIDENT)
      if (behind.length) await dropCandidates(merge, { id: experimentId, candidates: behind }).catch(() => {})
    }
    await patchPlot(merge, experimentId, plot.id, (current) => current.status === 'running' ? { ...current, status: signal.aborted ? 'cancelled' : 'complete' } : current)
  } catch (error) {
    await patchPlot(merge, experimentId, plot.id, (current) => ({ ...current, status: signal.aborted ? 'cancelled' : 'failed', error: error instanceof Error ? error.message : 'The plot failed.' })).catch(() => {})
  } finally {
    live.controllers.delete(key('plot', experimentId, plot.id))
  }
}

/** Plans the grid on the base recipe (a candidate's or the working one) and starts making its cells. The plot is returned at once. */
export async function startPlot(merge: MergeBackend, input: StartPlotInput): Promise<MergePlot> {
  await reconcileRuns(merge, { id: input.id })
  const [experiment, policy] = await Promise.all([requireExperiment(merge, input.id), policiesOf()])
  const recipe = baseRecipe(experiment, input.base)
  const prompts = promptIds(experiment, input.prompts)
  if (!experiment.engine) throw new Error('Add a model source first: test renders run on its engine.')
  if (!input.x.values.length) throw new Error('The X axis has no values.')
  if (input.y && !input.y.values.length) throw new Error('The Y axis has no values.')
  const cells = planPlot(recipe, input.x, input.y, modelView(experiment))
  if (!cells.length) throw new Error('The plot has no cells.')
  const max = limitOf(policy, 'plotCellsMax', 49)
  if (cells.length > max) throw new Error(`A plot has at most ${max} cells; this one has ${cells.length}.`)
  if (experiment.candidates.length + cells.length > policy.candidatesMax) throw new Error(`The plot needs ${cells.length} candidates; an experiment holds at most ${policy.candidatesMax}. Delete some first.`)
  const renderCount = (await merge.store.renders(input.id)).length
  if (renderCount + cells.length * prompts.length > policy.rendersMax) throw new Error(`The plot needs ${cells.length * prompts.length} renders; an experiment holds at most ${policy.rendersMax}. Delete some first.`)
  const plot: MergePlot = {
    id: uuidv7(), name: input.name.trim() || `Plot ${(experiment.plots?.length ?? 0) + 1}`, createdAt: Date.now(), base: input.base, x: input.x, y: input.y, prompts,
    status: 'running', error: null, cells: [],
  }
  await merge.store.updateExperiment(input.id, (current) => ({ ...current, plots: [...(current.plots ?? []), plot] }))
  const controller = new AbortController()
  live.controllers.set(key('plot', input.id, plot.id), controller)
  void drivePlot(merge, input.id, plot, cells, prompts, controller.signal)
  return plot
}

/** Stops a plot: no further cells, and the queued merges and renders of its cells are cancelled (finished ones stay). */
export async function cancelPlot(merge: MergeBackend, input: { id: string; plot: string }): Promise<{ cancelled: number }> {
  const experiment = await requireExperiment(merge, input.id)
  const plot = experiment.plots?.find((item) => item.id === input.plot)
  if (!plot) throw new Error('This plot no longer exists.')
  live.controllers.get(key('plot', input.id, plot.id))?.abort()
  let cancelled = 0
  const renders = await merge.store.renders(input.id)
  for (const cell of plot.cells) {
    const candidate = experiment.candidates.find((item) => item.id === cell.candidate)
    if (candidate && (candidate.status === 'queued' || candidate.status === 'merging')) cancelled += await merge.jobs.cancel(input.id, { candidate: candidate.id })
    for (const render of renders) {
      if (render.column.kind === 'candidate' && render.column.id === cell.candidate && (render.status === 'queued' || render.status === 'running')) cancelled += await merge.jobs.cancel(input.id, { render: render.id })
    }
  }
  await patchPlot(merge, input.id, plot.id, (current) => current.status === 'running' ? { ...current, status: 'cancelled' } : current)
  return { cancelled }
}

/** Removes a plot's record (its candidates and renders stay; delete them on the Candidates tab). A running plot is stopped first. */
export async function deletePlot(merge: MergeBackend, input: { id: string; plot: string }): Promise<{ ok: true }> {
  const experiment = await requireExperiment(merge, input.id)
  const plot = experiment.plots?.find((item) => item.id === input.plot)
  if (!plot) return { ok: true }
  if (plot.status === 'running') await cancelPlot(merge, input)
  await merge.store.updateExperiment(input.id, (current) => ({ ...current, plots: current.plots?.filter((item) => item.id !== input.plot) }))
  return { ok: true }
}

// ---- The goal judge -----------------------------------------------------------------------

const JUDGE_SYSTEM = [
  'You score one picture against a goal for an experiment that merges image models. Judge only what you see.',
  'Answer with exactly one JSON object and nothing else: {"score": <number from 0 to 10, one decimal>, "reason": "<one short sentence>"}.',
  '0 means the picture misses the goal completely or is broken, 5 means it meets the goal in part, 10 means it meets the goal and the prompt fully with no flaws.',
  'Deduct for visible artifacts, melted or deformed shapes, noise, washed-out color, and for ignoring the prompt.',
].join(' ')

/** The configured picture judge, or a plain message on why none can run. */
async function judgeOf() {
  const settings = await readSettings()
  const judge = settings.judge
  if (!judge) throw new Error('No picture judge is set. Choose a model that sees pictures in Settings › Plugins › Image › Picture judge, then start the optimizer.')
  const label = effectiveProvider(judge.provider, await readCatalog(), settings)?.label ?? judge.provider
  if (!effectiveProviderSettings(judge.provider, settings)?.enabled) throw new Error(`The picture judge's provider (${label}) is turned off. Turn it on in Settings › AI Providers.`)
  const credential = await getProviderApiKey(judge.provider)
  if (!credential.ok) throw new Error(`The picture judge's provider (${label}) has no key: ${credential.error}`)
  return judge
}

/** The last JSON object of `text` carrying a numeric `score`, else the first number after the word "score". */
function scoreOf(text: string): { score: number; reason: string | null } | null {
  const spans = text.match(/\{[^{}]*\}/g) ?? []
  for (const span of spans.reverse()) {
    try {
      const value = JSON.parse(span) as { score?: unknown; reason?: unknown }
      const score = typeof value.score === 'string' ? Number(value.score) : value.score
      if (typeof score === 'number' && Number.isFinite(score)) return { score: Math.max(0, Math.min(10, score)), reason: typeof value.reason === 'string' ? value.reason : null }
    } catch { /* not JSON: an earlier span may be */ }
  }
  const loose = /score\D{0,12}(\d+(?:\.\d+)?)/i.exec(text)
  return loose ? { score: Math.max(0, Math.min(10, Number(loose[1]))), reason: null } : null
}

/** Scores one render's picture (0-10) against the goal and the prompt it was drawn from. */
async function judgeRender(png: Uint8Array, goal: string, prompt: string, signal?: AbortSignal): Promise<{ score: number; reason: string | null }> {
  const judge = await judgeOf()
  const policies = await readPolicies()
  const timeout = new AbortController()
  const timer = setTimeout(() => timeout.abort(new DOMException('The picture judge did not answer in time.', 'TimeoutError')), policies.import.judgeTimeoutMs)
  const stop = signal ? AbortSignal.any([signal, timeout.signal]) : timeout.signal
  try {
    await aiProxy.ensureConfigured()
    const answer = await createAgentTurnClient().askModel({
      workspaceId: workspaceId(), provider: judge.provider, model: judge.model, system: JUDGE_SYSTEM,
      prompt: `Goal: ${goal}\nThe picture was drawn from this prompt: ${prompt}\nScore the picture.`,
      images: [pictureForModel(png, policies.agents.modelPictures)],
      reasoning: policies.judge.reasoning, thinkingTokens: policies.judge.thinkingTokens, label: 'Merge optimizer',
      source: { kind: 'judge', label: 'Picture judge · Merge optimizer' },
    }, stop)
    const scored = scoreOf(answer)
    if (!scored) throw new Error('The picture judge gave no score.')
    return scored
  } catch (error) {
    if (timeout.signal.aborted) throw new Error(`The picture judge did not answer within ${Math.round(policies.import.judgeTimeoutMs / 1000)} seconds.`)
    throw error
  } finally {
    clearTimeout(timer)
  }
}

// ---- The optimizer ------------------------------------------------------------------------

export type StartOptimizationInput = {
  id: string; name: string; goal: string; prompts: string[]; dimensions: MergeOptimizeDimension[]; budget: number; population: number; seed: number; base: string | null
}
type Trial = MergeOptimization['trials'][number]

const patchRun = async (merge: MergeBackend, experimentId: string, runId: string, change: (run: MergeOptimization) => MergeOptimization): Promise<MergeOptimization | null> => {
  let found: MergeOptimization | null = null
  await merge.store.updateExperiment(experimentId, (experiment) => ({
    ...experiment,
    optimizations: experiment.optimizations?.map((run) => run.id === runId ? (found = change(run)) : run),
  }))
  return found
}

const patchTrial = (merge: MergeBackend, experimentId: string, runId: string, candidate: string, change: (trial: Trial) => Trial) =>
  patchRun(merge, experimentId, runId, (run) => ({ ...run, trials: run.trials.map((trial) => trial.candidate === candidate ? change(trial) : trial) }))

const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length

/** One trial: merge, render, judge. A trial in flight always finishes (a stop is read between trials). */
async function runTrial(merge: MergeBackend, experimentId: string, run: MergeOptimization, recipe: MergeRecipe, view: ReturnType<typeof modelView>, round: number, values: number[], index: number): Promise<void> {
  const candidate = await addCandidate(merge, experimentId, applyDimensions(recipe, run.dimensions, values, view), `Opt ${index + 1}`, run.base, 'optimizer')
  const trial: Trial = { candidate: candidate.id, round, values, score: null, scores: {}, status: 'merging', note: null }
  await patchRun(merge, experimentId, run.id, (current) => ({ ...current, trials: [...current.trials, trial] }))
  const fail = (note: string) => patchTrial(merge, experimentId, run.id, candidate.id, (current) => ({ ...current, status: 'failed', note }))
  const { renders } = await renderTests(merge, { id: experimentId, columns: [{ kind: 'candidate', id: candidate.id }], prompts: run.prompts })
  await until(merge, experimentId, candidateDone(merge, experimentId, candidate.id))
  const merged = (await merge.store.experiment(experimentId))?.candidates.find((item) => item.id === candidate.id)
  if (!merged || merged.status !== 'ready') return void await fail(merged?.error ?? 'The merge did not finish.')
  await patchTrial(merge, experimentId, run.id, candidate.id, (current) => ({ ...current, status: 'rendering' }))
  await until(merge, experimentId, rendersDone(merge, experimentId, renders.map((render) => render.id)))
  await patchTrial(merge, experimentId, run.id, candidate.id, (current) => ({ ...current, status: 'judging' }))
  const finished = (await merge.store.renders(experimentId)).filter((render): render is MergeRender => renders.some((made) => made.id === render.id) && render.status === 'complete')
  if (!finished.length) return void await fail('No render finished.')
  const scores: Record<string, number> = {}
  let problem: string | null = null
  for (const render of finished) {
    try {
      const png = await merge.store.readImage(experimentId, render.id)
      if (!png) throw new Error('A render picture could not be read.')
      const scored = await judgeRender(png, run.goal, render.prompt)
      scores[render.id] = scored.score
      await rateRender(merge, { id: experimentId, render: render.id, score: scored.score, note: scored.reason })
    } catch (error) {
      problem = error instanceof Error ? error.message : 'A picture could not be scored.'
    }
  }
  const all = Object.values(scores)
  if (!all.length) return void await fail(problem ?? 'No picture could be scored.')
  const score = mean(all)
  await patchTrial(merge, experimentId, run.id, candidate.id, (current) => ({ ...current, status: 'done', score, scores, note: problem }))
  await merge.store.updateExperiment(experimentId, (experiment) => ({ ...experiment, candidates: experiment.candidates.map((item) => item.id === candidate.id ? { ...item, score } : item) }))
}

/** Between rounds, candidates outside the best `population` leave the engine's RAM (they merge again from their recipes if used). */
async function pruneResident(merge: MergeBackend, experimentId: string, run: MergeOptimization): Promise<void> {
  const ranked = run.trials.filter((trial) => trial.score !== null).sort((a, b) => (b.score ?? 0) - (a.score ?? 0))
  const behind = ranked.slice(run.population).map((trial) => trial.candidate)
  const failed = run.trials.filter((trial) => trial.score === null).map((trial) => trial.candidate)
  const out = [...behind, ...failed]
  if (out.length) await dropCandidates(merge, { id: experimentId, candidates: out }).catch(() => {})
}

async function driveOptimization(merge: MergeBackend, experimentId: string, runId: string, signal: AbortSignal): Promise<void> {
  const owner = key('optimization', experimentId, runId)
  try {
    const experiment = await requireExperiment(merge, experimentId)
    let run = experiment.optimizations?.find((item) => item.id === runId)
    if (!run) return
    const recipe = baseRecipe(experiment, run.base)
    const view = modelView(experiment)
    const start = startValues(recipe, run.dimensions, view)
    for (let round = 0; round < rounds(run); round++) {
      if (signal.aborted) break
      const left = run.budget - run.trials.length
      if (left <= 0) break
      const proposals = proposeTrials(run, round, start).slice(0, left)
      if (!proposals.length) break
      for (const values of proposals) {
        if (signal.aborted) break
        const index = run.trials.length
        await runTrial(merge, experimentId, run, recipe, view, round, values, index)
        const current = await patchRun(merge, experimentId, runId, (item) => ({ ...item, best: bestTrial(item.trials)?.candidate ?? item.best }))
        if (!current) return
        run = current
      }
      await pruneResident(merge, experimentId, run)
    }
    await patchRun(merge, experimentId, runId, (item) => ({ ...item, status: signal.aborted ? 'cancelled' : 'complete', best: bestTrial(item.trials)?.candidate ?? item.best }))
  } catch (error) {
    await patchRun(merge, experimentId, runId, (item) => ({ ...item, status: signal.aborted ? 'cancelled' : 'failed', error: error instanceof Error ? error.message : 'The optimizer failed.' })).catch(() => {})
  } finally {
    live.controllers.delete(owner)
    for (const [workspace, name] of live.optimizing) if (name === owner) live.optimizing.delete(workspace)
  }
}

/** Starts an optimizer run (one at a time per workspace). Refuses at once when no picture judge can run. The run is returned before its first trial. */
export async function startOptimization(merge: MergeBackend, input: StartOptimizationInput): Promise<MergeOptimization> {
  await reconcileRuns(merge, { id: input.id })
  const workspace = workspaceId()
  if (live.optimizing.has(workspace)) throw new Error('An optimizer run is already going in this workspace. Stop it first.')
  await judgeOf()
  const [experiment, policy] = await Promise.all([requireExperiment(merge, input.id), policiesOf()])
  const recipe = baseRecipe(experiment, input.base)
  const prompts = promptIds(experiment, input.prompts)
  if (!experiment.engine) throw new Error('Add a model source first: test renders run on its engine.')
  const goal = input.goal.trim()
  if (!goal) throw new Error('Say what the merge should look like: the judge scores the pictures against it.')
  if (!input.dimensions.length) throw new Error('Pick at least one thing to vary.')
  if (input.dimensions.some((dimension) => !(dimension.max > dimension.min))) throw new Error('Each dimension needs a maximum above its minimum.')
  const budgetMax = limitOf(policy, 'optimizeBudgetMax', 300)
  const budget = Math.floor(input.budget)
  if (budget < 1 || budget > budgetMax) throw new Error(`The budget is between 1 and ${budgetMax} candidates.`)
  if (experiment.candidates.length + budget > policy.candidatesMax) throw new Error(`The run may make ${budget} candidates; an experiment holds at most ${policy.candidatesMax}. Delete some first.`)
  const population = Math.max(1, Math.min(budget, Math.floor(input.population)))
  startValues(recipe, input.dimensions, modelView(experiment))
  const run: MergeOptimization = {
    id: uuidv7(), name: input.name.trim() || `Run ${(experiment.optimizations?.length ?? 0) + 1}`, createdAt: Date.now(), goal, prompts, dimensions: input.dimensions, budget, population,
    seed: Math.floor(input.seed), base: input.base, status: 'running', error: null, trials: [], best: null,
  }
  await merge.store.updateExperiment(input.id, (current) => ({ ...current, optimizations: [...(current.optimizations ?? []), run] }))
  const controller = new AbortController()
  const owner = key('optimization', input.id, run.id)
  live.controllers.set(owner, controller)
  live.optimizing.set(workspace, owner)
  void driveOptimization(merge, input.id, run.id, controller.signal)
  return run
}

/** Stops a run: the trial in flight finishes, then the run reads cancelled. */
export async function stopOptimization(merge: MergeBackend, input: { id: string; optimization: string }): Promise<MergeOptimization> {
  const owner = key('optimization', input.id, input.optimization)
  const controller = live.controllers.get(owner)
  const next = await patchRun(merge, input.id, input.optimization, (run) =>
    run.status === 'running' ? { ...run, status: controller ? 'stopping' : 'cancelled' } : run)
  if (!next) throw new Error('This optimizer run no longer exists.')
  controller?.abort()
  return next
}

/** Removes a run's record (its candidates and renders stay). A running one is stopped first and left to finish its trial in flight. */
export async function deleteOptimization(merge: MergeBackend, input: { id: string; optimization: string }): Promise<{ ok: true }> {
  live.controllers.get(key('optimization', input.id, input.optimization))?.abort()
  await merge.store.updateExperiment(input.id, (experiment) => ({ ...experiment, optimizations: experiment.optimizations?.filter((run) => run.id !== input.optimization) }))
  return { ok: true }
}

/** The best trial's recipe becomes the working recipe. */
export async function applyBest(merge: MergeBackend, input: { id: string; optimization: string }): Promise<MergeExperiment> {
  const experiment = await requireExperiment(merge, input.id)
  const run = experiment.optimizations?.find((item) => item.id === input.optimization)
  if (!run) throw new Error('This optimizer run no longer exists.')
  const best = run.best ?? bestTrial(run.trials)?.candidate ?? null
  if (!best) throw new Error('This run has no scored candidate yet.')
  const candidate = experiment.candidates.find((item) => item.id === best)
  if (!candidate) throw new Error('The best candidate was deleted.')
  return await updateRecipe(merge, { id: input.id, recipe: structuredClone(candidate.recipe) })
}
