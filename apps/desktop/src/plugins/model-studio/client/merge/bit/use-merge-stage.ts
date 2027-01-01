import { useMemo } from 'react'
import { type Stage, useStage } from '~/components/bit'
import type { MergeAnalysis, MergeCandidate, MergeOpNode, MergeOptimization, MergePlot, MergeRender, MergeSource, MergeRecipe } from '~/plugins/model-studio/contracts/merge'
import type { MergeExperimentView } from '../api'
import { MERGE_BIT } from './adapter'
import type { MergeBeat, MergeStaged } from './diff'

export { MERGE_BIT }
export type { MergeBeat, MergeStaged }

const NO_SOURCES: MergeSource[] = []
const NO_OPERATIONS: MergeOpNode[] = []
const NO_CANDIDATES: MergeCandidate[] = []
const NO_RENDERS: MergeRender[] = []
const NO_ANALYSES: MergeAnalysis[] = []
const NO_PLOTS: MergePlot[] = []
const NO_OPTIMIZATIONS: MergeOptimization[] = []

/** The model component as graph nodes: a graph's own, a single merge as one node (`merge`), none for a kept or engine-made one. */
function operationsOf(recipe: MergeRecipe | null): MergeOpNode[] {
  const model = recipe?.model
  if (!model) return NO_OPERATIONS
  if (model.mode === 'graph') return model.nodes
  if (model.mode !== 'merge') return NO_OPERATIONS
  return [{
    id: 'merge', label: 'Merge', method: model.method, base: model.base,
    inputs: model.inputs.map((input) => ({ ref: input.source, weight: input.weight, weights: null })),
    params: model.params, weights: model.weights, position: { x: 0, y: 0 },
  }]
}

/**
 * The experiment as the Merge page shows it: a staged copy of its sources, recipe operations, output, candidates, renders,
 * analyses, plots, optimizer runs and open tab (`useStage`). While the merge agent's turn runs (and shortly after), a change
 * the agent made appears as Bit performs it; the user's own edits, the first load and a switched-off avatar (or reduced
 * motion) show every change at once. `shown` is null until the experiment loads; the page renders from it when it is not.
 */
export function useMergeStage(experimentId: string, view: MergeExperimentView | undefined, options: { agentRunning: boolean; animate: boolean }): { stage: Stage<MergeStaged, MergeBeat> | null; shown: MergeStaged | null } {
  const experiment = view?.experiment
  const recipe = experiment?.recipe ?? null
  const operations = useMemo(() => operationsOf(recipe), [recipe?.model])
  const model = recipe?.model
  const outputNode = model?.mode === 'graph' ? model.output : model?.mode === 'merge' ? 'merge' : null
  const settings = recipe?.output ?? null
  const output = useMemo(() => ({ node: outputNode, settings }), [outputNode, settings])
  const live: MergeStaged | null = experiment ? {
    sources: experiment.sources ?? NO_SOURCES,
    operations,
    output,
    candidates: experiment.candidates ?? NO_CANDIDATES,
    renders: view?.renders ?? NO_RENDERS,
    analyses: experiment.analyses ?? NO_ANALYSES,
    plots: experiment.plots ?? NO_PLOTS,
    optimizations: experiment.optimizations ?? NO_OPTIMIZATIONS,
    tab: experiment.view?.tab ?? 'build',
  } : null
  return useStage(MERGE_BIT, experimentId, live, options)
}
