import * as v from 'valibot'
import { agentIdSchema } from '~/lib/agents/validation'
import type { AppPolicies } from '~/lib/policies/schema'
import { list, text, positiveInteger } from '~/lib/validation/bounds'
import type {
  ComponentRecipe, MergeExperiment, MergeLibrary, MergeRecipe, MergeRender, MergeSaveForm, MergeSweepSpec, MergeWeights,
} from './merge'

const timestamp = v.pipe(v.number(), v.finite(), v.minValue(0))
const finite = v.pipe(v.number(), v.finite())
const count = v.pipe(v.number(), v.integer(), v.minValue(0))
const paramValues = v.record(v.string(), v.union([finite, v.boolean()]))

export const mergeIdSchema = agentIdSchema

/** The stored file of one experiment's renders. */
export type MergeRendersFile = MergeRender[]

const methodIds = [
  'weighted_sum', 'slerp', 'geometric_sum', 'add_cosine_a', 'add_cosine_b', 'crossover', 'tensor_sum', 'top_k_tensor_sum', 'rotate',
  'n_average', 'geometric_median',
  'add_difference', 'train_difference', 'add_opposite', 'clamped_add_opposite', 'add_perpendicular', 'multiply_quotient',
  'task_arithmetic', 'ties', 'dare', 'della', 'breadcrumbs', 'model_stock',
] as const
const loraMethodIds = ['concat', 'sum', 'task_arithmetic', 'ties', 'dare', 'della', 'breadcrumbs'] as const
const architectureIds = ['krea2', 'qwen-image-2.1', 'flux1', 'flux3-klein', 'sdxl', 'generic'] as const

/**
 * Schemas for Merge Exp's stored documents and the recipe the API takes. With policies, text bounds and counts apply (new and
 * changed values); with null only the stored format is checked, so lowering a policy never hides what is already saved.
 */
export function createMergeValidation(policies: AppPolicies | null) {
  const limits = policies?.validation
  const merge = policies?.studio.merge
  const nameSchema = v.pipe(text(limits?.nameChars), v.trim(), v.minLength(1))
  const labelSchema = text(limits?.labelChars)
  const descriptionSchema = text(limits?.descriptionChars)
  const promptSchema = text(limits?.promptChars)
  const longText = text(limits?.longTextChars)
  const errorSchema = v.nullable(text(limits?.errorChars))
  const pathName = v.pipe(text(limits?.pathChars), v.minLength(1))
  const identifier = text(limits?.identifierChars)
  const tags = list(text(limits?.tagChars), limits?.tagCount)
  const letter = v.pipe(v.string(), v.regex(/^[A-Z]{1,3}$/, 'A source letter is A, B, C…'))
  const progressSchema = v.nullable(v.strictObject({ stage: v.string(), value: finite, max: finite }))

  // custom regex rules ([pattern, α], first match wins) come before the matrix
  const rulePattern = v.pipe(v.string(), v.minLength(1), v.maxLength(512))
  const weightsSchema: v.GenericSchema<unknown, MergeWeights> = v.strictObject({
    default: finite,
    matrix: v.record(v.string(), v.record(v.string(), finite)),
    rules: v.optional(v.pipe(v.array(v.tuple([rulePattern, finite])), v.maxLength(200))),
  })
  const inputSchema = v.strictObject({ source: letter, weight: finite })
  // a graph's references are source letters or operation ids (`n1`, `n2` …)
  const opId = v.pipe(v.string(), v.regex(/^n\d{1,6}$/, 'An operation id is n1, n2…'))
  const opRef = v.pipe(v.string(), v.regex(/^(?:[A-Z]{1,3}|n\d{1,6})$/, 'A source letter or an operation id'))
  const point = v.strictObject({ x: finite, y: finite })
  const opInputSchema = v.strictObject({ ref: opRef, weight: finite, weights: v.nullable(weightsSchema) })
  const opNodeSchema = v.strictObject({
    id: opId, label: labelSchema, method: v.picklist(methodIds), base: v.nullable(opRef),
    inputs: list(opInputSchema, merge?.sourcesMax), params: paramValues, weights: weightsSchema, position: point,
  })
  const componentSchema: v.GenericSchema<unknown, ComponentRecipe> = v.variant('mode', [
    v.strictObject({ mode: v.literal('engine') }),
    v.strictObject({ mode: v.literal('keep'), source: letter }),
    v.strictObject({
      mode: v.literal('merge'), method: v.picklist(methodIds), base: v.nullable(letter),
      inputs: list(inputSchema, merge?.sourcesMax), params: paramValues, weights: weightsSchema,
    }),
    v.strictObject({
      mode: v.literal('graph'), nodes: list(opNodeSchema, merge?.graphNodesMax),
      output: v.pipe(v.string(), v.regex(/^(?:|[A-Z]{1,3}|n\d{1,6})$/, 'A source letter or an operation id')),
      positions: v.optional(v.record(v.string(), point)),
    }),
  ])
  const loraSchema = v.strictObject({ source: letter, strength: finite, clipStrength: finite, weights: v.nullable(weightsSchema) })
  const outputSchema = v.strictObject({
    dtype: v.picklist(['bf16', 'fp16', 'fp32']), preview: v.picklist(['full', 'int8']), device: v.picklist(['auto', 'cuda', 'cpu']),
    seed: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER)), clamp: v.boolean(),
  })
  const rankSchema = merge ? v.pipe(positiveInteger, v.maxValue(merge.loraRankMax)) : positiveInteger
  const rank = v.nullable(rankSchema)
  const loraMergeSchema = v.strictObject({
    method: v.picklist(loraMethodIds), params: paramValues, rank, weights: weightsSchema, base: v.nullable(letter),
  })
  const recipeSchema: v.GenericSchema<unknown, MergeRecipe> = v.strictObject({
    kind: v.picklist(['model', 'lora']), architecture: v.picklist(architectureIds),
    model: componentSchema, textEncoder: componentSchema, vae: componentSchema,
    loras: list(loraSchema, merge?.lorasMax), lora: v.nullable(loraMergeSchema), output: outputSchema,
  })

  const sourceSchema = v.strictObject({
    id: letter, record: pathName, sha256: v.nullable(v.pipe(v.string(), v.maxLength(128))), name: labelSchema, version: v.nullable(labelSchema),
    family: v.nullable(identifier), kind: v.picklist(['checkpoint', 'diffusion-model', 'text-encoder', 'vae', 'lora']),
    feeds: v.picklist(['model', 'text_encoder', 'vae', 'lora']), folder: identifier, file: pathName,
    precision: v.nullable(identifier), quantized: v.nullable(identifier), size: count, triggerWords: tags,
    mergedFrom: v.nullable(v.array(labelSchema)),
  })

  const reportSchema = v.strictObject({
    key: v.string(), worker: v.picklist(['comfyui', 'comfyui-video']), bytes: count, tensors: count, merged: count, copied: count, seconds: finite,
    warnings: v.array(v.string()), dequantized: v.array(v.strictObject({ source: v.string(), format: v.string(), layers: count })),
    preview: v.picklist(['int8', 'full']), kept: v.boolean(), device: v.string(),
  })
  const candidateSchema = v.strictObject({
    id: mergeIdSchema, name: nameSchema, recipe: recipeSchema, createdAt: timestamp,
    status: v.picklist(['queued', 'merging', 'ready', 'failed', 'cancelled']), progress: progressSchema, error: errorSchema,
    report: v.nullable(reportSchema),
    saved: v.nullable(v.strictObject({
      records: v.array(v.strictObject({ part: v.picklist(['model', 'text_encoder', 'vae', 'lora']), record: v.string(), name: labelSchema })),
      at: timestamp,
    })),
    sweep: v.nullable(v.strictObject({ id: v.string(), label: labelSchema })),
    note: longText,
    parent: v.optional(v.nullable(v.string())),
    origin: v.optional(v.picklist(['manual', 'sweep', 'plot', 'optimizer', 'agent', 'import'])),
    score: v.optional(v.nullable(finite)),
  })

  const testPromptSchema = v.strictObject({ id: mergeIdSchema, prompt: promptSchema, negative: promptSchema, seed: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER)) })
  const optionalPositive = v.nullable(v.pipe(v.number(), v.finite(), v.minValue(0)))
  const setupSchema = v.strictObject({ width: optionalPositive, height: optionalPositive, steps: optionalPositive, sampler: v.nullable(identifier), cfg: optionalPositive })
  const columnSchema = v.variant('kind', [
    v.strictObject({ kind: v.literal('candidate'), id: v.string() }),
    v.strictObject({ kind: v.literal('source'), id: v.string() }),
  ])

  const saveFormSchema: v.GenericSchema<unknown, MergeSaveForm> = v.strictObject({
    candidate: v.string(), name: v.pipe(text(limits?.nameChars)), version: labelSchema, description: descriptionSchema,
    triggerWords: tags, tags, baseModel: identifier, nsfw: v.boolean(),
    parts: v.strictObject({
      model: v.boolean(), textEncoder: v.boolean(), vae: v.boolean(),
      lora: v.nullable(v.strictObject({ rank: rankSchema })),
    }),
    previews: v.pipe(v.array(v.string()), v.maxLength(4)),
    fastCopy: v.boolean(),
  })

  const sweepValues = list(finite, merge?.sweepMax)
  const sweepSchema: v.GenericSchema<unknown, MergeSweepSpec> = v.variant('dimension', [
    v.strictObject({ dimension: v.literal('strength'), values: v.pipe(sweepValues, v.minLength(1)) }),
    v.strictObject({ dimension: v.literal('default'), values: v.pipe(sweepValues, v.minLength(1)) }),
    v.strictObject({ dimension: v.literal('param'), param: identifier, values: v.pipe(sweepValues, v.minLength(1)) }),
    v.strictObject({ dimension: v.literal('preset'), presets: v.pipe(list(identifier, merge?.sweepMax), v.minLength(1)) }),
  ])

  // ---- analyses, plots, optimizer runs, presets ----
  const componentName = v.picklist(['model', 'text_encoder', 'vae'])
  const sample = v.pipe(v.number(), v.finite(), v.minValue(0.001), v.maxValue(1))
  const members = list(letter, merge?.sourcesMax)
  const analysisSpecSchema = v.variant('kind', [
    v.strictObject({ kind: v.literal('compare'), component: componentName, members, anchor: letter, base: v.nullable(letter), sample }),
    v.strictObject({ kind: v.literal('decompose'), component: componentName, target: letter, parents: members, base: letter, sample }),
    v.strictObject({ kind: v.literal('contribution'), component: componentName, candidate: mergeIdSchema, members, sample }),
  ])
  const analysisSchema = v.strictObject({
    id: mergeIdSchema, name: nameSchema, spec: analysisSpecSchema, createdAt: timestamp, finishedAt: v.nullable(timestamp),
    status: v.picklist(['queued', 'running', 'complete', 'failed', 'cancelled']), progress: progressSchema, error: errorSchema, key: v.nullable(v.string()),
  })

  // results are the engine's own files: extra keys (`key`, `tag`) are dropped, not refused
  const numbers = v.record(v.string(), finite)
  const compareResultSchema = v.object({
    kind: v.literal('compare'), anchor: v.string(), base: v.nullable(v.string()), members: v.array(v.string()), sample: finite, seconds: finite,
    keys: v.array(v.object({
      key: v.string(), numel: count, shape: v.array(count), norms: numbers, rel: numbers, cos: numbers,
      tnorm: v.optional(numbers), tcos: v.optional(numbers), conflict: v.optional(finite),
    })),
    pairs: v.record(v.string(), v.object({ cos: finite, rel: finite, tcos: v.optional(finite) })),
  })
  const decomposeResultSchema = v.object({
    kind: v.literal('decompose'), target: v.string(), parents: v.array(v.string()), base: v.string(), sample: finite, seconds: finite,
    keys: v.array(v.object({ key: v.string(), numel: count, coef: numbers, r2: finite, residual: finite })),
    overall: v.object({ coef: numbers, r2: finite }),
  })
  const contributionResultSchema = v.object({
    kind: v.literal('contribution'), candidate: v.string(), members: v.array(v.string()), sample: finite, seconds: finite,
    keys: v.array(v.object({ key: v.string(), numel: count, rel: numbers, cos: numbers })),
  })
  const analysisResultSchema = v.variant('kind', [compareResultSchema, decomposeResultSchema, contributionResultSchema])

  const axisSchema = v.strictObject({
    kind: v.picklist(['strength', 'default', 'band', 'block', 'element', 'param', 'input-weight', 'preset', 'method']),
    node: v.nullable(opId), target: v.nullable(identifier),
    values: list(v.union([finite, identifier]), merge?.plotCellsMax), label: labelSchema,
  })
  const plotSchema = v.strictObject({
    id: mergeIdSchema, name: nameSchema, createdAt: timestamp, base: v.nullable(v.string()), x: axisSchema, y: v.nullable(axisSchema),
    prompts: list(promptSchema, merge?.promptsMax), status: v.picklist(['running', 'complete', 'failed', 'cancelled']), error: errorSchema,
    cells: list(v.strictObject({ x: count, y: count, candidate: v.string() }), merge?.plotCellsMax),
  })

  const dimensionSchema = v.strictObject({
    kind: v.picklist(['band', 'block', 'element', 'param', 'input-weight']), node: v.nullable(opId), target: identifier, min: finite, max: finite,
  })
  const trialSchema = v.strictObject({
    candidate: v.string(), round: count, values: v.array(finite), score: v.nullable(finite), scores: numbers,
    status: v.picklist(['merging', 'rendering', 'judging', 'done', 'failed']), note: v.nullable(longText),
  })
  const optimizationSchema = v.strictObject({
    id: mergeIdSchema, name: nameSchema, createdAt: timestamp, goal: text(limits?.instructionChars), prompts: list(promptSchema, merge?.promptsMax),
    dimensions: list(dimensionSchema, 64),
    budget: merge ? v.pipe(positiveInteger, v.maxValue(merge.optimizeBudgetMax)) : positiveInteger, population: positiveInteger,
    seed: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER)), base: v.nullable(v.string()),
    status: v.picklist(['running', 'stopping', 'complete', 'failed', 'cancelled']), error: errorSchema,
    trials: list(trialSchema, merge?.optimizeBudgetMax), best: v.nullable(v.string()),
  })

  const presetSchema = v.strictObject({
    id: mergeIdSchema, name: nameSchema, architecture: v.picklist(architectureIds), component: componentName, weights: weightsSchema, createdAt: timestamp,
  })
  const presetLibrarySchema = v.strictObject({
    schemaVersion: v.literal(1), kind: v.literal('merge-presets'), presets: list(presetSchema, merge?.presetsMax),
  })

  // ---- activation traces ----
  const traceInfoSchema = v.strictObject({
    status: v.picklist(['queued', 'running', 'complete', 'failed', 'cancelled']), error: errorSchema, createdAt: timestamp, bytes: v.nullable(count),
  })
  const maskSchema = v.strictObject({ id: mergeIdSchema, phrase: text(limits?.labelChars), source: v.picklist(['sam', 'drawn']), createdAt: timestamp })
  const traceHeaderSchema = v.strictObject({
    v: v.literal(1), render: v.string(), arch: v.string(), grid: count, buckets: count, steps: count, width: count, height: count,
    tokens: v.strictObject({ h: count, w: count }),
    modules: v.array(v.strictObject({
      name: v.string(), kind: v.picklist(['linear', 'block', 'attention', 'mlp']), energy: v.array(finite), gain: v.array(finite),
      map: v.pipe(v.number(), v.integer(), v.minValue(-1)),
    })),
  })

  const overlaySchema = v.strictObject({
    analysis: v.nullable(v.string()),
    metric: v.nullable(v.picklist(['rel', 'cos', 'conflict', 'tnorm', 'coef', 'r2', 'activation', 'region'])),
    source: v.nullable(v.string()),
    trace: v.optional(v.nullable(v.string())),
    mask: v.optional(v.nullable(v.string())),
    baseline: v.optional(v.nullable(v.string())),
  })

  const experimentSchema: v.GenericSchema<unknown, MergeExperiment> = v.strictObject({
    schemaVersion: v.literal(1), kind: v.literal('merge-experiment'),
    id: mergeIdSchema, name: nameSchema, createdAt: timestamp, updatedAt: timestamp,
    mergeKind: v.picklist(['model', 'lora']), architecture: v.nullable(v.picklist(architectureIds)), engine: v.nullable(identifier),
    sources: list(sourceSchema, merge?.sourcesMax), nextSource: count,
    blocks: v.partial(v.strictObject({ model: v.array(v.string()), text_encoder: v.array(v.string()), vae: v.array(v.string()) })),
    recipe: v.nullable(recipeSchema),
    candidates: list(candidateSchema, merge?.candidatesMax),
    tests: v.strictObject({ prompts: list(testPromptSchema, merge?.promptsMax), setup: setupSchema, columns: v.array(columnSchema) }),
    saveForm: v.nullable(saveFormSchema),
    status: v.nullable(v.strictObject({
      goal: text(limits?.instructionChars),
      steps: v.array(v.strictObject({ text: text(limits?.instructionChars), done: v.boolean() })),
    })),
    view: v.strictObject({
      candidate: v.nullable(v.string()), compare: v.nullable(v.tuple([v.string(), v.string()])),
      tab: v.optional(v.picklist(['build', 'analyze', 'test', 'plot', 'optimize', 'candidates'])),
      node: v.optional(v.nullable(v.string())),
      overlay: v.optional(overlaySchema),
    }),
    analyses: v.optional(list(analysisSchema, merge?.analysesMax)),
    plots: v.optional(list(plotSchema, merge?.analysesMax)),
    optimizations: v.optional(list(optimizationSchema, merge?.analysesMax)),
  })

  const renderSchema: v.GenericSchema<unknown, MergeRender> = v.strictObject({
    id: mergeIdSchema, column: columnSchema, prompt: promptSchema, seed: v.pipe(v.number(), v.integer(), v.minValue(0), v.maxValue(Number.MAX_SAFE_INTEGER)),
    status: v.picklist(['queued', 'running', 'complete', 'failed', 'cancelled']), error: errorSchema, progress: progressSchema,
    createdAt: timestamp, finishedAt: v.nullable(timestamp), score: v.nullable(finite), note: v.nullable(longText),
    parameters: v.nullable(v.record(v.string(), v.union([v.string(), v.number(), v.boolean(), v.null(), v.array(v.object({ name: v.string(), strength: v.number() }))]))),
    trace: v.optional(v.nullable(traceInfoSchema)),
    masks: v.optional(v.array(maskSchema)),
  })
  const rendersSchema = list(renderSchema, merge?.rendersMax)

  const librarySchema: v.GenericSchema<unknown, MergeLibrary> = v.strictObject({
    schemaVersion: v.literal(1), kind: v.literal('merge-library'),
    experiments: list(v.strictObject({
      id: mergeIdSchema, name: nameSchema, architecture: v.nullable(v.picklist(architectureIds)), mergeKind: v.picklist(['model', 'lora']),
      updatedAt: timestamp, candidates: count,
    }), merge?.experimentsMax),
    current: v.nullable(mergeIdSchema),
  })

  /** A new experiment: its name and what it merges. */
  const createSchema = v.strictObject({ name: nameSchema, mergeKind: v.picklist(['model', 'lora']) })

  return {
    nameSchema, weightsSchema, componentSchema, recipeSchema, sourceSchema, candidateSchema, testPromptSchema, setupSchema, columnSchema,
    saveFormSchema, sweepSchema, experimentSchema, renderSchema, rendersSchema, librarySchema, createSchema, outputSchema, descriptionSchema,
    opNodeSchema, analysisSpecSchema, analysisSchema, compareResultSchema, decomposeResultSchema, contributionResultSchema, analysisResultSchema,
    axisSchema, plotSchema, dimensionSchema, optimizationSchema, presetSchema, presetLibrarySchema, overlaySchema, traceInfoSchema, maskSchema, traceHeaderSchema,
    parseCreate: (value: unknown) => v.parse(createSchema, value),
    parseMergeExperiment: (value: unknown) => v.parse(experimentSchema, value),
    parseMergeLibrary: (value: unknown) => v.parse(librarySchema, value),
    parseMergeRenders: (value: unknown): MergeRendersFile => v.parse(rendersSchema, value),
    parseMergeRecipe: (value: unknown) => v.parse(recipeSchema, value),
    parseMergeSaveForm: (value: unknown) => v.parse(saveFormSchema, value),
    parseMergeSweep: (value: unknown) => v.parse(sweepSchema, value),
    parseMergeAnalysisSpec: (value: unknown) => v.parse(analysisSpecSchema, value),
    parseMergeAnalysis: (value: unknown) => v.parse(analysisSchema, value),
    parseMergeAnalysisResult: (value: unknown) => v.parse(analysisResultSchema, value),
    parseMergePlot: (value: unknown) => v.parse(plotSchema, value),
    parseMergeOptimization: (value: unknown) => v.parse(optimizationSchema, value),
    parseMergePresets: (value: unknown) => v.parse(presetLibrarySchema, value),
    parseMergeTraceHeader: (value: unknown) => v.parse(traceHeaderSchema, value),
  }
}
