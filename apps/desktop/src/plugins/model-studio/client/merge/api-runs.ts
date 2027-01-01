import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { MergeAxis, MergeExperiment, MergeOptimization, MergeOptimizeDimension, MergePlot } from '~/plugins/model-studio/contracts/merge'
import { forgeIdSchema } from '~/plugins/model-studio/contracts/validation'

/**
 * Server functions for Merge Exp's XY plots and optimizer (src/plugins/model-studio/server/merge/runs.ts). The runs are
 * part of the experiment's document, so `mergeExperimentQuery` (api.ts) shows their progress; a mutation needs nothing more.
 */
const id = forgeIdSchema
/** Structured inputs are checked by the domain and the run; here they only have to be objects. */
const shaped = <T>() => v.custom<T>((value) => typeof value === 'object' && value !== null)
const runs = async () => import('~/plugins/model-studio/server/merge/runs')
const backend = async () => (await import('~/plugins/model-studio/server/merge/service')).mergeBackend
const name = v.pipe(v.string(), v.trim(), v.maxLength(200))
const finite = v.pipe(v.number(), v.finite())

// ---- XY plots -----------------------------------------------------------------------------

/** Starts an XY plot: one candidate per cell, merged and rendered in order after this call returns. */
export const startMergePlot = createServerFn({ method: 'POST' })
  .validator((value: { id: string; name: string; base: string | null; x: MergeAxis; y: MergeAxis | null; prompts: string[] }) =>
    v.parse(v.strictObject({ id, name, base: v.nullable(id), x: shaped<MergeAxis>(), y: v.nullable(shaped<MergeAxis>()), prompts: v.array(id) }), value))
  .handler(async ({ data }): Promise<MergePlot> => (await runs()).startPlot(await backend(), data))

/** Stops a plot: no more cells, and its queued merges and renders are cancelled. */
export const cancelMergePlot = createServerFn({ method: 'POST' })
  .validator((value: { id: string; plot: string }) => v.parse(v.strictObject({ id, plot: id }), value))
  .handler(async ({ data }): Promise<{ cancelled: number }> => (await runs()).cancelPlot(await backend(), data))

/** Removes a plot's record; its candidates and renders stay. */
export const deleteMergePlot = createServerFn({ method: 'POST' })
  .validator((value: { id: string; plot: string }) => v.parse(v.strictObject({ id, plot: id }), value))
  .handler(async ({ data }): Promise<{ ok: true }> => (await runs()).deletePlot(await backend(), data))

// ---- Optimizer ----------------------------------------------------------------------------

/** Starts a judge-scored optimizer run; refused with the reason when no picture judge can run. */
export const startMergeOptimization = createServerFn({ method: 'POST' })
  .validator((value: {
    id: string; name: string; goal: string; prompts: string[]; dimensions: MergeOptimizeDimension[]; budget: number; population: number; seed: number; base: string | null
  }) =>
    v.parse(v.strictObject({
      id, name, goal: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(2000)), prompts: v.array(id),
      dimensions: v.pipe(v.array(shaped<MergeOptimizeDimension>()), v.minLength(1), v.maxLength(64)),
      budget: v.pipe(v.number(), v.integer(), v.minValue(1)), population: v.pipe(v.number(), v.integer(), v.minValue(1)), seed: finite, base: v.nullable(id),
    }), value))
  .handler(async ({ data }): Promise<MergeOptimization> => (await runs()).startOptimization(await backend(), data))

/** Stops a run after the trial in flight. */
export const stopMergeOptimization = createServerFn({ method: 'POST' })
  .validator((value: { id: string; optimization: string }) => v.parse(v.strictObject({ id, optimization: id }), value))
  .handler(async ({ data }): Promise<MergeOptimization> => (await runs()).stopOptimization(await backend(), data))

export const deleteMergeOptimization = createServerFn({ method: 'POST' })
  .validator((value: { id: string; optimization: string }) => v.parse(v.strictObject({ id, optimization: id }), value))
  .handler(async ({ data }): Promise<{ ok: true }> => (await runs()).deleteOptimization(await backend(), data))

/** The run's best candidate's recipe becomes the working recipe. */
export const applyMergeOptimizationBest = createServerFn({ method: 'POST' })
  .validator((value: { id: string; optimization: string }) => v.parse(v.strictObject({ id, optimization: id }), value))
  .handler(async ({ data }): Promise<MergeExperiment> => (await runs()).applyBest(await backend(), data))
