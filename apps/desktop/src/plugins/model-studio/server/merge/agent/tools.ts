import * as v from 'valibot'
import { engineRegistry } from '~/lib/engines'
import { engineLines, lineTitle } from '~/lib/image-inference/lines'
import { generationGuide } from '~/lib/image-inference/instructions'
import { defineTool, excerpt, once, useConfiguredTool, type AgentToolResult, type JsonValue } from '~/server/agents/tools'
import type { Toolset, ToolsetContext } from '~/server/agents/toolsets/types'
import { verdictText } from '~/server/agents/judging'
import { pictureForModel } from '~/server/agents/model-picture'
import { decodePng } from '~/server/image-runs/thumbnail'
import { createModelScout, ScoutRefusal } from '~/server/model-scout'
import type {
  ComponentRecipe, MergeAnalysisSpec, MergeAxis, MergeComponent, MergeExperiment, MergeLora, MergeMethodId, MergeOptimization, MergeOptimizeDimension, MergePlot, MergeRecipe, MergeRender,
  MergeSaveForm, MergeSweepSpec, MergeTestColumn, MergeWeights,
} from '../../../contracts/merge'
import type { ArchitectureView } from '../../../domain/merge/architectures'
import { axisChoices, axisValueLabel, type AxisChoice } from '../../../domain/merge/axes'
import { addOperation, connect, disconnect, removeOperation, setOperation, setOutput, toGraph, updateOperation } from '../../../domain/merge/graph'
import { applyPreset, curve, emptyWeights, scaleWeights, setBand, setBlock, setCell, setElement } from '../../../domain/merge/matrix'
import { LORA_MERGE_METHODS, MERGE_METHODS, methodDefaults } from '../../../domain/merge/methods'
import { recipeSummary, validateRecipe } from '../../../domain/merge/recipe'
import * as service from './service'
import {
  analysisWords, baseSourceId, cancelOnAbort, columnLabel, DOC, experimentOf, FALLBACK_ENGINE, feeding, findAnalysis, findCandidate, findColumn, findOptimization, findPlot, findPrompt, findRender,
  findSource, mean, n2, n3, newCandidates, newPrompt, newRenders, operationIn, rateRender, recipeOf, renderFor, rendersOf, residencyOf, resolveRef, sameColumn, settleAnalysis, settleCandidates,
  settleOptimization, settlePlot, settleRenders, settleTraces, viewOf, weightsWords, withComponent,
} from './work'

/**
 * The merge agent's tools on one experiment (agent doc `toolsets/model-merge`): flat tools with plain values. Every change
 * goes through the merge service, the same functions the page uses, so the page shows what the agent did as it happens.
 * Merges, test renders, analyses, plots, traces and optimizer runs run in the merge engine's queues; a tool that needs one
 * waits for it (stopping the turn stops the wait). The agent cannot save a model: `fill_save_form` only fills the Save form
 * for the user to check.
 */
const COMPONENTS = ['model', 'text_encoder', 'vae'] as const
const AXIS_KINDS = ['strength', 'default', 'band', 'block', 'element', 'param', 'input-weight', 'preset', 'method'] as const

/** The model scout, on the experiment's engine line (the engine its test renders run on), offered by this toolset's `scout_models` entry. */
const scout = createModelScout({
  toolset: 'model-merge',
  listed: 'scout_models',
  use: 'add_source (with the record id or name)',
  line: async (context) => {
    const experiment = await experimentOf(context).catch(() => { throw new ScoutRefusal('This experiment no longer exists.') })
    const engine = engineRegistry(context.catalog).image.find((item) => item.id === (experiment.engine ?? FALLBACK_ENGINE))
    if (!engine) throw new ScoutRefusal('This experiment has no image engine, so there is no engine line to scout for.')
    const lines = engineLines(context.docs.prompting)
    const line = lines.find((item) => item.engine === engine.id && item.depth === 0) ?? null
    if (!line) throw new ScoutRefusal(`The agent docs have no prompting for ${engine.id}.`)
    return { engine, line, lines, title: lineTitle(lines, line.id) }
  },
  active: (context) => {
    if (!context.imageInference) throw new Error('The merge tools need the agent\'s image engine.')
    return context.imageInference
  },
})

/** The turn's image inference (catalog `imageEngine`): the experiment's engine, resolved by the profile. */
function inferenceOf(context: ToolsetContext) {
  if (!context.imageInference) throw new Error('The merge tools need the agent\'s image engine.')
  return context.imageInference
}

function register(context: ToolsetContext) {
  const limits = context.policies.validation
  const merge = context.policies.studio.merge
  /** A merge policy limit that a policy document of an older version may not carry yet. */
  const limit = (name: string, fallback: number) => (merge as unknown as Record<string, number | undefined>)[name] ?? fallback
  const id = context.ownerId
  // tools that judge pictures are not offered to a model that cannot see: offered, a local model tends to work around a
  // refusal by hand, so the instructions say what to answer instead
  const SIGHT = new Set(['look', 'rate', 'compare'])
  const declare = (tool: Parameters<typeof useConfiguredTool>[2]) => {
    if (!context.images && SIGHT.has(tool.name)) return
    useConfiguredTool(context, 'model-merge', tool)
  }
  const describe = (tool: string) => context.docs.render(DOC, `Tool: ${tool}`, {
    sources_max: String(merge.sourcesMax), loras_max: String(merge.lorasMax), sweep_max: String(merge.sweepMax), prompts_max: String(merge.promptsMax),
    test_prompts: String(merge.testPrompts), rank_max: String(merge.loraRankMax),
  })
  const failed = (error: string): AgentToolResult => ({ output: { ok: false, error } })
  /** A tool's body: its refusals (`Error`) come back as a result the agent reads, a stopped turn stays stopped. */
  const guarded = (toolCallId: string, run: () => Promise<AgentToolResult | { output: unknown }>) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
    try { return await run() as AgentToolResult } catch (error) {
      context.signal.throwIfAborted()
      return failed(error instanceof Error ? error.message : String(error))
    }
  })
  const needEyes = () => { if (!context.images) throw new Error('This needs a model that sees pictures, and the model in use does not. Tell the user it needs a model that takes images (chosen in Settings › AI Providers); do not work around it by hand.') }

  const text = (max: number) => v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(max))
  const refInput = text(limits.pathChars)
  const component = v.picklist(COMPONENTS)
  const params = v.record(v.string(), v.union([v.number(), v.boolean()]))
  const number = v.pipe(v.number(), v.finite())
  const names = (list: readonly string[]) => list.join(', ') || 'none'

  /** One recipe change: the new recipe is written through the service; the answer carries the summary and what is still wrong with it. */
  async function change(edit: (recipe: MergeRecipe, experiment: MergeExperiment) => MergeRecipe, extra: Record<string, JsonValue> = {}): Promise<AgentToolResult> {
    const experiment = await experimentOf(context)
    const next = edit(recipeOf(experiment), experiment)
    await service.updateRecipe(context.services, { id, recipe: next })
    const after = await experimentOf(context)
    const problems = after.recipe ? validateRecipe(after, after.recipe) : []
    return { output: { ok: true, ...extra, recipe: after.recipe ? recipeSummary(after.recipe, after.sources) : null, ...(problems.length ? { problems } : {}) } }
  }
  /** The answer of `change` with more in it, which the edit itself only knows once it ran. */
  const plus = (result: AgentToolResult, more: Record<string, JsonValue>): AgentToolResult => ({ output: { ...(result.output as Record<string, JsonValue>), ...more } })

  /** The sources a list of references means, which must feed the component. */
  function sourcesFor(experiment: MergeExperiment, refs: readonly string[], target: MergeComponent | 'lora') {
    return refs.map((ref) => {
      const source = findSource(experiment, ref)
      if (source.feeds !== target) throw new Error(`${source.id} (${source.name}) feeds the ${source.feeds.replace('_', ' ')}, not the ${target.replace('_', ' ')}.`)
      return source
    })
  }

  /** Method parameters checked against the method's own list and ranges. */
  const checkParams = (method: string, given: Record<string, number | boolean>, specs: { name: string; kind: string; min?: number; max?: number }[]) => {
    for (const [name, value] of Object.entries(given)) {
      const spec = specs.find((item) => item.name === name)
      if (!spec) throw new Error(`${method} has no parameter "${name}". Its parameters: ${names(specs.map((item) => item.name))}.`)
      if (spec.kind === 'number' && typeof value === 'number' && ((spec.min !== undefined && value < spec.min) || (spec.max !== undefined && value > spec.max))) throw new Error(`${name} is ${spec.min} to ${spec.max}.`)
    }
  }

  /**
   * Where a weights map lives for a call: a baked LoRA's, a LoRA merge's, an operation's α grid, or one input's own multiplier
   * curve (`input`). `save` writes a new map back into the recipe.
   */
  type Spot = { view: ArchitectureView; target: MergeComponent; current: MergeWeights; save: (weights: MergeWeights) => MergeRecipe; where: string }
  function spotOf(recipe: MergeRecipe, experiment: MergeExperiment, at: { component?: MergeComponent; lora?: string; node?: string; input?: string }): Spot {
    const target = at.component ?? 'model'
    const view = viewOf(experiment, recipe.kind === 'lora' || at.lora ? 'model' : target)
    if (at.lora) {
      const index = recipe.loras.findIndex((item) => item.source === findSource(experiment, at.lora!).id)
      if (index < 0) throw new Error(`${at.lora} is not one of this recipe's LoRAs: bake_lora adds it.`)
      return {
        view, target, where: `the baked LoRA ${at.lora}`, current: recipe.loras[index].weights ?? emptyWeights(view, 1),
        save: (weights) => ({ ...recipe, loras: recipe.loras.map((item, order) => order === index ? { ...item, weights } : item) }),
      }
    }
    if (recipe.kind === 'lora') {
      if (at.input) throw new Error('A LoRA merge has no per-input curves: its LoRAs take a strength each (bake_lora).')
      const current = recipe.lora?.weights
      if (!current) throw new Error('This experiment has no LoRA merge settings yet: add_source the LoRAs first.')
      return { view, target, where: 'the LoRA merge', current, save: (weights) => ({ ...recipe, lora: recipe.lora ? { ...recipe.lora, weights } : recipe.lora }) }
    }
    const { value, op } = operationIn(recipe, target, at.node)
    if (at.input) {
      const ref = resolveRef(experiment, value, target, at.input)
      const index = op.inputs.findIndex((item) => item.ref === ref)
      if (index < 0) throw new Error(`${at.input} is not an input of ${op.id}. Its inputs: ${names(op.inputs.map((item) => item.ref))}.`)
      return {
        view, target, where: `the curve of input ${ref} on ${op.id}`, current: op.inputs[index].weights ?? emptyWeights(view, 1),
        save: (weights) => withComponent(recipe, target, updateOperation(value, op.id, { inputs: op.inputs.map((item, order) => order === index ? { ...item, weights } : item) })),
      }
    }
    return { view, target, where: `${op.id} (${op.label})`, current: op.weights, save: (weights) => withComponent(recipe, target, updateOperation(value, op.id, { weights })) }
  }

  // ---- Sources ----

  declare(defineTool({
    name: 'models',
    description: describe('models'),
    input: v.strictObject({ feeds: v.optional(v.picklist(['model', 'text_encoder', 'vae', 'lora'])), query: v.optional(v.pipe(v.string(), v.maxLength(limits.queryChars)), '') }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      const { options } = await service.sourceOptions(context.services, { id, feeds: data.feeds ?? 'model', query: data.query })
      const shown = options.slice(0, context.policies.images.listModels)
      return {
        output: {
          ok: true, total: options.length, ...(options.length > shown.length ? { more: options.length - shown.length } : {}),
          models: shown.map((option): JsonValue => ({
            record: option.record, name: option.name, ...(option.version ? { version: option.version } : {}), family: option.family, precision: option.precision,
            ...(option.quantized ? { quantized: option.quantized } : {}), size_gb: Math.round(option.size / 1e8) / 10,
            ...(option.triggerWords.length ? { triggers: option.triggerWords } : {}), ...(option.mergedFrom ? { merged_from: option.mergedFrom } : {}),
            ...(experiment.sources.some((source) => source.record === option.record) ? { in_experiment: true } : {}),
            compatible: option.compatible, ...(option.problem ? { problem: option.problem } : {}),
          })),
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'read_model',
    description: describe('read_model'),
    input: v.strictObject({ model: refInput }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      const known = (() => { try { return findSource(experiment, data.model) } catch { return null } })()
      let record = known?.record ?? data.model
      if (!known) {
        const { options } = await service.sourceOptions(context.services, { id, feeds: 'model', query: data.model })
        const wanted = data.model.toLowerCase()
        const option = options.find((item) => item.record === data.model) ?? options.find((item) => item.name.toLowerCase() === wanted) ?? (options.length === 1 ? options[0] : undefined)
        if (option) record = option.record
      }
      const client = context.services.modelStore ? await context.services.modelStore().catch(() => null) : null
      if (!client) throw new Error('The model library could not be read.')
      const { record: page, nsfw } = await client.model(record, undefined, context.signal)
      if (nsfw.nsfw && !(await context.services.allowNsfw?.())) throw new Error(`"${page.name}" is hidden by this workspace's NSFW setting.`)
      const origin = page.origin
      return {
        output: {
          ok: true, record: page.id, name: page.name, ...(page.version ? { version: page.version } : {}), ...(page.baseModel ? { base_model: page.baseModel } : {}),
          ...(known ? { source: known.id, family: known.family, precision: known.precision, quantized: known.quantized, feeds: known.feeds } : {}),
          triggers: page.triggerWords, tags: page.tags.slice(0, 12), ...(page.description ? { description: excerpt(page.description, 1200) } : {}),
          ...(origin.via === 'merge' ? { merged: { method: (origin.recipe as { method?: string }).method ?? null, parents: origin.parents.map((parent) => `${parent.name} (${parent.role})`) } } : {}),
          ...(page.notes ? { notes: excerpt(page.notes, 400) } : {}),
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'add_source',
    description: describe('add_source'),
    input: v.strictObject({ model: refInput, feeds: v.optional(v.picklist(['model', 'text_encoder', 'vae', 'lora'])) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const before = await experimentOf(context)
      if (before.sources.length >= merge.sourcesMax) return failed(`An experiment holds at most ${merge.sourcesMax} sources: remove one first.`)
      const feeds = data.feeds ?? 'model'
      const { options } = await service.sourceOptions(context.services, { id, feeds, query: data.model })
      const wanted = data.model.trim().toLowerCase()
      const exact = options.filter((item) => item.record === data.model.trim() || item.name.toLowerCase() === wanted || `${item.name} ${item.version ?? ''}`.trim().toLowerCase() === wanted)
      const pool = exact.length ? exact : options
      if (!pool.length) return failed(`No installed ${feeds.replace('_', ' ')} matches "${data.model}". models lists them; scout_models looks for more.`)
      if (pool.length > 1) return failed(`"${data.model}" matches ${pool.length} files: ${pool.slice(0, 6).map((item) => `${item.name}${item.version ? ` ${item.version}` : ''} (${item.record})`).join('; ')}. Name one exactly or use its record id.`)
      const option = pool[0]
      if (!option.compatible) return failed(`${option.name} does not fit this experiment: ${option.problem ?? 'its tensors differ from the base'}.`)
      await service.addSource(context.services, { id, record: option.record, feeds })
      const after = await experimentOf(context)
      const added = after.sources.find((source) => !before.sources.some((old) => old.id === source.id))
      return {
        output: {
          ok: true, source: added?.id ?? null, name: option.name, architecture: after.architecture, engine: after.engine, ...(added?.quantized ? { quantized: added.quantized, note: 'dequantized on the fly while merging' } : {}),
          ...(added?.mergedFrom ? { merged_from: added.mergedFrom } : {}), sources: after.sources.map((source) => `${source.id} = ${source.name}`),
          ...(after.recipe ? { recipe: recipeSummary(after.recipe, after.sources) } : {}),
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'remove_source',
    description: describe('remove_source'),
    input: v.strictObject({ source: refInput }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      const source = findSource(experiment, data.source)
      await service.removeSource(context.services, { id, source: source.id })
      const after = await experimentOf(context)
      return { output: { ok: true, removed: `${source.id} = ${source.name}`, sources: after.sources.map((item) => `${item.id} = ${item.name}`), ...(after.recipe ? { recipe: recipeSummary(after.recipe, after.sources) } : {}) } }
    }),
  }))

  declare(defineTool({
    name: 'replace_source',
    description: describe('replace_source'),
    input: v.strictObject({ source: refInput, model: refInput }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      const source = findSource(experiment, data.source)
      const { options } = await service.sourceOptions(context.services, { id, feeds: source.feeds, query: data.model })
      const wanted = data.model.trim().toLowerCase()
      const exact = options.filter((item) => item.record === data.model.trim() || item.name.toLowerCase() === wanted || `${item.name} ${item.version ?? ''}`.trim().toLowerCase() === wanted)
      const pool = (exact.length ? exact : options).filter((item) => item.record !== source.record)
      if (!pool.length) return failed(`No other installed ${source.feeds.replace('_', ' ')} matches "${data.model}". models lists them.`)
      if (pool.length > 1) return failed(`"${data.model}" matches ${pool.length} files: ${pool.slice(0, 6).map((item) => `${item.name}${item.version ? ` ${item.version}` : ''} (${item.record})`).join('; ')}. Name one exactly or use its record id.`)
      const option = pool[0]
      if (!option.compatible && option.problem && !/already/i.test(option.problem)) return failed(`${option.name} does not fit this experiment: ${option.problem}.`)
      await service.replaceSource(context.services, { id, source: source.id, record: option.record })
      const after = await experimentOf(context)
      return {
        output: {
          ok: true, replaced: `${source.id} was ${source.name}, now ${option.name}`, sources: after.sources.map((item) => `${item.id} = ${item.name}`),
          note: `Every merge step that reads ${source.id} now reads ${option.name}; ${source.id}'s old pictures were deleted, so render again to compare.`,
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'tensors',
    description: describe('tensors'),
    input: v.strictObject({ query: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(200))), limit: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(80))) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const tensors = await service.readTensors(context.services, id)
      if (!tensors) return failed('The tensor list is not available yet: add a model source first, and try again in a moment.')
      let pattern: RegExp | null = null
      if (data.query) {
        try { pattern = new RegExp(data.query) } catch { return failed(`"${data.query}" is not a valid regular expression.`) }
      }
      const hits = tensors.filter((item) => !pattern || pattern.test(item.key))
      return {
        output: {
          ok: true, total: tensors.length, matching: hits.length,
          tensors: hits.slice(0, data.limit ?? 30).map((item) => `${item.key}${item.shape ? ` [${item.shape.join('×')}]` : ''}${item.quantized ? ` (${item.quantized})` : ''}`),
          ...(hits.length > (data.limit ?? 30) ? { more: hits.length - (data.limit ?? 30) } : {}),
        },
      }
    }),
  }))

  // ---- The recipe ----

  declare(defineTool({
    name: 'set_inputs',
    description: describe('set_inputs'),
    input: v.strictObject({
      component: v.optional(component), node: v.optional(refInput),
      inputs: v.pipe(v.array(v.strictObject({ source: refInput, weight: v.optional(number) })), v.minLength(1), v.maxLength(8)),
      base: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.pathChars))),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => change((recipe, experiment) => {
      const target = data.component ?? 'model'
      if (recipe.kind === 'lora') {
        const loras: MergeLora[] = sourcesFor(experiment, data.inputs.map((item) => item.source), 'lora').map((source, at) => {
          const weight = data.inputs[at].weight ?? 1
          return { source: source.id, strength: weight, clipStrength: weight, weights: recipe.loras.find((item) => item.source === source.id)?.weights ?? null }
        })
        return { ...recipe, loras }
      }
      const { value, op } = operationIn(recipe, target, data.node)
      const spec = MERGE_METHODS[op.method]
      // an input is a source letter or another operation of the graph; an operation never reads itself or what reads it
      const chosen = data.inputs.map((item) => ({ ref: resolveRef(experiment, value, target, item.source, op.id), weight: item.weight ?? 1 }))
      const baseRef = data.base === undefined ? op.base : /^(none|null|-)$/i.test(data.base) ? null : resolveRef(experiment, value, target, data.base, op.id)
      const base = spec.needsBase ? baseRef ?? chosen[0].ref : null
      // methods without a base take every ingredient as an input, in order
      const list = spec.needsBase ? chosen.filter((item) => item.ref !== base) : chosen
      const inputs = list.map((item) => ({ ref: item.ref, weight: item.weight, weights: op.inputs.find((old) => old.ref === item.ref)?.weights ?? null }))
      return withComponent(recipe, target, updateOperation(value, op.id, { base, inputs }))
    })),
  }))

  /** The method (and its parameters, label and rank) of a merge operation, or of the LoRA merge. */
  function methodEdit(recipe: MergeRecipe, experiment: MergeExperiment, data: { component?: MergeComponent; node?: string; method?: string; params?: Record<string, number | boolean>; rank?: number | null; label?: string }): MergeRecipe {
    const target = data.component ?? 'model'
    if (recipe.kind === 'lora') {
      const current = recipe.lora
      if (!current) throw new Error('This experiment has no LoRA merge settings yet: add_source the LoRAs first.')
      const method = (data.method ?? current.method) as keyof typeof LORA_MERGE_METHODS
      const spec = LORA_MERGE_METHODS[method]
      if (!spec) throw new Error(`"${data.method}" is not a LoRA merge method. They are: ${names(Object.keys(LORA_MERGE_METHODS))}.`)
      checkParams(method, data.params ?? {}, spec.params)
      const keep = method === current.method ? current.params : {}
      return { ...recipe, lora: { ...current, method, params: { ...methodDefaults(method as MergeMethodId), ...keep, ...(data.params ?? {}) }, rank: data.rank === undefined ? current.rank : data.rank } }
    }
    const { value, op } = operationIn(recipe, target, data.node)
    const method = (data.method ?? op.method) as MergeMethodId
    const spec = MERGE_METHODS[method]
    if (!spec) throw new Error(`"${data.method}" is not a merge method. They are: ${names(Object.keys(MERGE_METHODS))}.`)
    checkParams(method, data.params ?? {}, spec.params)
    const switched = method !== op.method
    const keep = switched ? {} : op.params
    // a method that needs a base takes the first ingredient as it; one that needs none takes them all as inputs
    const everyone = [...new Set([...(op.base ? [op.base] : []), ...op.inputs.map((item) => item.ref)])]
    const base = spec.needsBase ? op.base ?? everyone[0] ?? feeding(experiment, target)[0]?.id ?? null : null
    const refs = spec.needsBase
      ? (switched ? everyone.filter((ref) => ref !== base) : op.inputs.map((item) => item.ref))
      : (switched ? everyone : op.inputs.map((item) => item.ref))
    const inputs = refs.map((ref) => ({ ref, weight: op.inputs.find((item) => item.ref === ref)?.weight ?? 1, weights: op.inputs.find((item) => item.ref === ref)?.weights ?? null }))
    const weights = switched && op.weights.default === MERGE_METHODS[op.method].alphaDefault && !Object.keys(op.weights.matrix).length ? { ...op.weights, default: spec.alphaDefault } : op.weights
    return withComponent(recipe, target, updateOperation(value, op.id, {
      method, base, inputs, params: { ...methodDefaults(method), ...keep, ...(data.params ?? {}) }, weights, ...(data.label ? { label: data.label } : {}),
    }))
  }

  declare(defineTool({
    name: 'set_method',
    description: describe('set_method'),
    input: v.strictObject({
      method: v.optional(text(40)), params: v.optional(params), rank: v.optional(v.nullable(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(merge.loraRankMax)))),
      component: v.optional(component), node: v.optional(refInput),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => change((recipe, experiment) => methodEdit(recipe, experiment, data), data.method ? { method: data.method } : {})),
  }))

  declare(defineTool({
    name: 'set_weights',
    description: describe('set_weights'),
    input: v.strictObject({
      component: v.optional(component), lora: v.optional(refInput), node: v.optional(refInput), input: v.optional(refInput),
      reset: v.optional(number), preset: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))), value: v.optional(number),
      set: v.optional(v.pipe(v.array(v.strictObject({
        band: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))), block: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))),
        element: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))), value: number,
      })), v.maxLength(64))),
      curve: v.optional(v.strictObject({ band: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))), from: number, to: number, shape: v.optional(v.picklist(['linear', 'smooth', 'bell', 'step'])) })),
      rules: v.optional(v.pipe(v.array(v.strictObject({ pattern: text(200), value: number })), v.maxLength(64))),
      scale: v.optional(number), default: v.optional(number),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      let words = ''
      const result = await change((recipe, experiment) => {
        const spot = spotOf(recipe, experiment, data)
        const view = spot.view
        const keepRules = spot.current.rules
        let weights: MergeWeights = spot.current
        if (data.reset !== undefined) weights = emptyWeights(view, data.reset)
        if (data.preset) {
          if (!view.presets.some((item) => item.id === data.preset)) throw new Error(`"${data.preset}" is not a preset of this architecture. Its presets: ${names(view.presets.map((item) => item.id))}.`)
          weights = applyPreset(view, weights, data.preset, data.value)
        }
        for (const item of data.set ?? []) {
          const unknown = (kind: string, value: string) => new Error(`"${value}" is not a ${kind} of this component. Blocks: ${names(view.blocks.map((entry) => entry.id))}; bands: ${names(view.bands.map((entry) => entry.id))}; elements: ${names(view.elements.map((entry) => entry.id))}.`)
          if (item.block && !view.blocks.some((entry) => entry.id === item.block)) throw unknown('block', item.block)
          if (item.band && !view.bands.some((entry) => entry.id === item.band)) throw unknown('band', item.band)
          if (item.element && !view.elements.some((entry) => entry.id === item.element)) throw unknown('element', item.element)
          if (item.block && item.element) weights = setCell(view, weights, item.block, item.element, item.value)
          else if (item.block) weights = setBlock(view, weights, item.block, item.value)
          else if (item.band) weights = setBand(view, weights, item.band, item.value)
          else if (item.element) weights = setElement(view, weights, item.element, item.value)
          else throw new Error('Each entry of set names a band, a block, an element, or a block and an element.')
        }
        if (data.curve) weights = curve(view, weights, { band: data.curve.band, from: data.curve.from, to: data.curve.to, shape: data.curve.shape ?? 'linear' })
        if (data.scale !== undefined) weights = scaleWeights(weights, data.scale)
        if (data.default !== undefined) weights = { ...weights, default: data.default }
        // the regex rules ride along unless this call replaces them: they come before the grid, first match wins
        if (data.rules) {
          for (const rule of data.rules) {
            try { new RegExp(rule.pattern) } catch { throw new Error(`The rule "${rule.pattern}" is not a valid regular expression.`) }
          }
          weights = { ...weights, rules: data.rules.map((rule): [string, number] => [rule.pattern, rule.value]) }
        } else if (keepRules?.length && !weights.rules?.length) weights = { ...weights, rules: keepRules }
        words = weightsWords(view, weights)
        return spot.save(weights)
      })
      return plus(result, { weights: words })
    }),
  }))

  declare(defineTool({
    name: 'set_component',
    description: describe('set_component'),
    input: v.strictObject({ component, mode: v.picklist(['engine', 'keep', 'merge']), source: v.optional(refInput) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => change((recipe, experiment) => {
      if (recipe.kind === 'lora') throw new Error('A LoRA merge leaves the components alone: they are the engine\'s own.')
      const target = data.component
      let next: ComponentRecipe
      if (data.mode === 'engine') next = { mode: 'engine' }
      else if (data.mode === 'keep') {
        if (!data.source) throw new Error('keep needs a source: the one whose component is kept unchanged.')
        next = { mode: 'keep', source: sourcesFor(experiment, [data.source], target)[0].id }
      } else {
        const sources = feeding(experiment, target)
        if (sources.length < 2) throw new Error(`Merging the ${target.replace('_', ' ')} needs two sources that feed it: add_source with feeds="${target}".`)
        const spec = MERGE_METHODS.weighted_sum
        next = { mode: 'merge', method: 'weighted_sum', base: null, inputs: sources.slice(0, 8).map((source) => ({ source: source.id, weight: 1 })), params: methodDefaults('weighted_sum'), weights: emptyWeights(viewOf(experiment, target), spec.alphaDefault) }
      }
      return withComponent(recipe, target, next)
    })),
  }))

  declare(defineTool({
    name: 'bake_lora',
    description: describe('bake_lora'),
    input: v.strictObject({ lora: refInput, strength: v.optional(number), clip_strength: v.optional(number), remove: v.optional(v.boolean()) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => change((recipe, experiment) => {
      const source = findSource(experiment, data.lora)
      if (source.feeds !== 'lora') throw new Error(`${source.id} (${source.name}) is not a LoRA: add_source it with feeds="lora".`)
      if (data.remove) return { ...recipe, loras: recipe.loras.filter((item) => item.source !== source.id) }
      const current = recipe.loras.find((item) => item.source === source.id)
      if (!current && recipe.loras.length >= merge.lorasMax) throw new Error(`A recipe holds at most ${merge.lorasMax} LoRAs.`)
      const strength = data.strength ?? current?.strength ?? 1
      const entry: MergeLora = { source: source.id, strength, clipStrength: data.clip_strength ?? current?.clipStrength ?? strength, weights: current?.weights ?? null }
      return { ...recipe, loras: current ? recipe.loras.map((item) => item.source === source.id ? entry : item) : [...recipe.loras, entry] }
    })),
  }))

  declare(defineTool({
    name: 'set_output',
    description: describe('set_output'),
    input: v.strictObject({
      dtype: v.optional(v.picklist(['bf16', 'fp16', 'fp32'])), preview: v.optional(v.picklist(['full', 'int8'])), device: v.optional(v.picklist(['auto', 'cuda', 'cpu'])),
      seed: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))), clamp: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => change((recipe) => ({
      ...recipe, output: {
        dtype: data.dtype ?? recipe.output.dtype, preview: data.preview ?? recipe.output.preview, device: data.device ?? recipe.output.device,
        seed: data.seed ?? recipe.output.seed, clamp: data.clamp ?? recipe.output.clamp,
      },
    }))),
  }))

  // ---- The recipe graph ----

  declare(defineTool({
    name: 'add_operation',
    description: describe('add_operation'),
    input: v.strictObject({
      method: text(40), label: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.nameChars))), component: v.optional(component),
      inputs: v.optional(v.pipe(v.array(v.strictObject({ source: refInput, weight: v.optional(number) })), v.maxLength(8))),
      base: v.optional(refInput), params: v.optional(params), result: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      let created = ''
      const result = await change((recipe, experiment) => {
        if (recipe.kind === 'lora') throw new Error('A LoRA merge is one method over its LoRAs: there is no graph of operations (set_method).')
        const target = data.component ?? 'model'
        const { value } = operationIn(recipe, target)
        const graph = toGraph(value, experiment.sources)
        const max = limit('graphNodesMax', 24)
        if (graph.nodes.length >= max) throw new Error(`A graph holds at most ${max} operations.`)
        const method = data.method as MergeMethodId
        const spec = MERGE_METHODS[method]
        if (!spec) throw new Error(`"${data.method}" is not a merge method. They are: ${names(Object.keys(MERGE_METHODS))}.`)
        checkParams(method, data.params ?? {}, spec.params)
        const added = addOperation(graph, method, viewOf(experiment, target))
        created = added.id
        const chosen = (data.inputs ?? []).map((item) => ({ ref: resolveRef(experiment, added.graph, target, item.source, added.id), weight: item.weight ?? 1 }))
        const baseRef = data.base ? resolveRef(experiment, added.graph, target, data.base, added.id) : null
        const base = spec.needsBase ? baseRef ?? chosen[0]?.ref ?? null : null
        const list = spec.needsBase ? chosen.filter((item) => item.ref !== base) : chosen
        let next = setOperation(added.graph, added.id, {
          ...(data.label ? { label: data.label } : {}), base, inputs: list.map((item) => ({ ref: item.ref, weight: item.weight, weights: null })), params: { ...methodDefaults(method), ...(data.params ?? {}) },
        })
        if (data.result) next = setOutput(next, added.id)
        return withComponent(recipe, target, next)
      })
      return plus(result, { operation: created })
    }),
  }))

  declare(defineTool({
    name: 'connect',
    description: describe('connect'),
    input: v.strictObject({
      node: refInput, from: v.optional(refInput), slot: v.optional(v.union([v.literal('base'), v.pipe(v.number(), v.integer(), v.minValue(0))])),
      weight: v.optional(number), remove: v.optional(v.boolean()), component: v.optional(component),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => change((recipe, experiment) => {
      if (recipe.kind === 'lora') throw new Error('A LoRA merge has no graph of operations.')
      const target = data.component ?? 'model'
      const { value, op } = operationIn(recipe, target, data.node)
      const graph = toGraph(value, experiment.sources)
      if (data.remove) {
        if (data.slot === undefined) throw new Error('Say which connection to remove: slot "base" or an input number from 0.')
        return withComponent(recipe, target, disconnect(graph, { node: op.id, slot: data.slot }))
      }
      if (!data.from) throw new Error('Say what to connect: from is a source letter or another operation.')
      const from = resolveRef(experiment, graph, target, data.from, op.id)
      const slot = data.slot === undefined ? op.inputs.length : data.slot
      let next = connect(graph, { from, to: op.id, slot })
      if (data.weight !== undefined && slot !== 'base') {
        const updated = next.nodes.find((item) => item.id === op.id)!
        next = setOperation(next, op.id, { inputs: updated.inputs.map((input, at) => at === slot ? { ...input, weight: data.weight! } : input) })
      }
      return withComponent(recipe, target, next)
    })),
  }))

  declare(defineTool({
    name: 'remove_operation',
    description: describe('remove_operation'),
    input: v.strictObject({ node: refInput, component: v.optional(component) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => change((recipe, experiment) => {
      if (recipe.kind === 'lora') throw new Error('A LoRA merge has no graph of operations.')
      const target = data.component ?? 'model'
      const { value, op, ops } = operationIn(recipe, target, data.node)
      if (ops.length < 2) throw new Error('This is the only operation: a recipe needs one. Change it with set_method or set_inputs instead.')
      return withComponent(recipe, target, removeOperation(toGraph(value, experiment.sources), op.id))
    })),
  }))

  declare(defineTool({
    name: 'set_operation',
    description: describe('set_operation'),
    input: v.strictObject({
      node: v.optional(refInput), label: v.optional(v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(limits.nameChars))), method: v.optional(text(40)), params: v.optional(params),
      result: v.optional(v.boolean()), component: v.optional(component),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => change((recipe, experiment) => {
      if (recipe.kind === 'lora') throw new Error('A LoRA merge is one method over its LoRAs: use set_method.')
      const target = data.component ?? 'model'
      let next = methodEdit(recipe, experiment, data)
      if (data.result) {
        const { value, op } = operationIn(next, target, data.node)
        next = withComponent(next, target, setOutput(toGraph(value, experiment.sources), op.id))
      }
      return next
    })),
  }))

  // ---- Merging ----

  declare(defineTool({
    name: 'merge',
    description: describe('merge'),
    input: v.strictObject({ name: v.optional(text(limits.nameChars)) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const before = await experimentOf(context)
      const recipe = recipeOf(before)
      const problems = validateRecipe(before, recipe)
      if (problems.length) return failed(`The recipe is not ready: ${problems.join('; ')}`)
      if (before.candidates.length >= merge.candidatesMax) return failed(`An experiment holds at most ${merge.candidatesMax} candidates: delete or drop some first.`)
      const activity = context.record({ kind: 'merge', label: `Merging: ${recipeSummary(recipe, before.sources)}`, status: 'running', detail: null, imageId: null })
      try {
        await service.mergeCandidate(context.services, { id, name: data.name })
        const made = newCandidates(before, await experimentOf(context))
        const done = await settleCandidates(context, made.map((item) => item.id))
        const candidate = done[0]
        if (!candidate || candidate.status !== 'ready') {
          context.update(activity, { status: 'failed', detail: candidate?.error ?? 'The merge did not finish.' })
          return failed(`The merge ${candidate?.status ?? 'did not run'}${candidate?.error ? `: ${candidate.error}` : ''}.`)
        }
        const report = candidate.report
        context.update(activity, { status: 'done', label: `Merged ${candidate.name}`, detail: report ? `${Math.round(report.seconds)} s` : null })
        return {
          output: {
            ok: true, candidate: candidate.name, id: candidate.id, status: candidate.status, summary: recipeSummary(candidate.recipe, before.sources),
            ...(report ? { seconds: Math.round(report.seconds), merged: report.merged, copied: report.copied, in_ram: report.kept, fast_copy: report.preview === 'int8', ...(report.warnings.length ? { warnings: report.warnings.slice(0, 6) } : {}), ...(report.dequantized.length ? { dequantized: report.dequantized.map((item) => `${item.source}: ${item.format} (${item.layers} layers)`) } : {}) } : {}),
          },
        }
      } catch (error) {
        context.update(activity, { status: 'failed', detail: error instanceof Error ? error.message : String(error) })
        throw error
      }
    }),
  }))

  declare(defineTool({
    name: 'sweep',
    description: describe('sweep'),
    input: v.strictObject({
      dimension: v.picklist(['strength', 'default', 'param', 'preset']),
      values: v.optional(v.pipe(v.array(number), v.minLength(1), v.maxLength(merge.sweepMax))), param: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))),
      presets: v.optional(v.pipe(v.array(v.pipe(v.string(), v.trim(), v.maxLength(40))), v.minLength(1), v.maxLength(merge.sweepMax))), render: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const before = await experimentOf(context)
      const recipe = recipeOf(before)
      const problems = validateRecipe(before, recipe)
      if (problems.length) return failed(`The recipe is not ready: ${problems.join('; ')}`)
      let sweep: MergeSweepSpec
      if (data.dimension === 'preset') {
        if (!data.presets) return failed('A preset sweep needs presets: a list of preset ids (set_weights names them when one is wrong).')
        sweep = { dimension: 'preset', presets: data.presets }
      } else {
        if (!data.values) return failed(`A ${data.dimension} sweep needs values: up to ${merge.sweepMax} numbers.`)
        if (data.dimension === 'param') {
          if (!data.param) return failed('A param sweep needs param: the name of the method\'s parameter.')
          sweep = { dimension: 'param', param: data.param, values: data.values }
        } else sweep = { dimension: data.dimension, values: data.values }
      }
      if (before.candidates.length + (data.values?.length ?? data.presets?.length ?? 0) > merge.candidatesMax) return failed(`An experiment holds at most ${merge.candidatesMax} candidates.`)
      const activity = context.record({ kind: 'sweep', label: `Sweeping ${data.dimension}`, status: 'running', detail: null, imageId: null })
      try {
        const renders = await rendersOf(context)
        await service.sweep(context.services, { id, sweep, render: data.render ?? false })
        const made = newCandidates(before, await experimentOf(context))
        const done = await settleCandidates(context, made.map((item) => item.id))
        const afterRenders = newRenders(renders, await rendersOf(context))
        if (data.render && afterRenders.length) {
          cancelOnAbort(context, afterRenders.map((item) => item.id))
          await settleRenders(context, afterRenders.map((item) => item.id))
        }
        context.update(activity, { status: 'done', label: `Swept ${data.dimension}: ${done.filter((item) => item.status === 'ready').length} of ${made.length} merged`, detail: null })
        return {
          output: {
            ok: true, candidates: done.map((item): JsonValue => ({ candidate: item.name, id: item.id, status: item.status, ...(item.sweep ? { sweep: item.sweep.label } : {}), ...(item.error ? { error: excerpt(item.error, 160) } : {}) })),
            ...(data.render ? { renders: afterRenders.length } : {}),
          },
        }
      } catch (error) {
        context.update(activity, { status: 'failed', detail: error instanceof Error ? error.message : String(error) })
        throw error
      }
    }),
  }))

  declare(defineTool({
    name: 'drop',
    description: describe('drop'),
    input: v.strictObject({ candidates: v.optional(v.pipe(v.array(refInput), v.minLength(1), v.maxLength(64))), all: v.optional(v.boolean()) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      if (!data.all && !data.candidates) return failed('Say which candidates to drop, or all=true.')
      const ids = data.all ? undefined : data.candidates!.map((ref) => findCandidate(experiment, ref).id)
      await service.dropCandidates(context.services, { id, ...(ids ? { candidates: ids } : { all: true }) })
      const residency = await residencyOf(context.services)
      return { output: { ok: true, dropped: ids ? ids.length : 'all', note: 'A dropped candidate stays in the list and merges again from its recipe when a render needs it.', ram_used_gb: Math.round(residency.used / 1e8) / 10, ram_budget_gb: Math.round(residency.budget / 1e8) / 10 } }
    }),
  }))

  declare(defineTool({
    name: 'fork',
    description: describe('fork'),
    input: v.strictObject({ candidate: refInput }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      const candidate = findCandidate(experiment, data.candidate)
      await service.forkCandidate(context.services, { id, candidate: candidate.id })
      const after = await experimentOf(context)
      const problems = after.recipe ? validateRecipe(after, after.recipe) : []
      return { output: { ok: true, forked: candidate.name, recipe: after.recipe ? recipeSummary(after.recipe, after.sources) : null, ...(problems.length ? { problems } : {}), note: 'The working recipe is now this candidate\'s; the next merge is its child (the lineage tree shows it).' } }
    }),
  }))

  // ---- Test prompts and renders ----

  declare(defineTool({
    name: 'set_prompts',
    description: describe('set_prompts'),
    input: v.strictObject({
      prompts: v.optional(v.pipe(v.array(v.strictObject({ prompt: text(limits.promptChars), negative: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.promptChars))), seed: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))) })), v.minLength(1), v.maxLength(merge.promptsMax))),
      add: v.optional(v.boolean()),
      width: v.optional(v.pipe(v.number(), v.integer(), v.minValue(64))), height: v.optional(v.pipe(v.number(), v.integer(), v.minValue(64))),
      steps: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(200))), sampler: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.nameChars))), cfg: v.optional(number),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      if (!experiment.engine) return failed('This architecture has no image engine, so it has no test renders.')
      const kept = data.add ? experiment.tests.prompts : []
      const fresh = (data.prompts ?? []).map((item) => newPrompt(item.prompt, item.negative ?? '', item.seed))
      const prompts = data.prompts ? [...kept, ...fresh] : experiment.tests.prompts
      if (prompts.length > merge.promptsMax) return failed(`An experiment holds at most ${merge.promptsMax} test prompts.`)
      const setup = {
        width: data.width ?? experiment.tests.setup.width, height: data.height ?? experiment.tests.setup.height, steps: data.steps ?? experiment.tests.setup.steps,
        sampler: data.sampler ?? experiment.tests.setup.sampler, cfg: data.cfg ?? experiment.tests.setup.cfg,
      }
      await service.setTests(context.services, { id, prompts, setup, columns: experiment.tests.columns })
      return { output: { ok: true, prompts: prompts.map((item, at) => `${at + 1}. ${excerpt(item.prompt, 120)} (seed ${item.seed})`), setup } }
    }),
  }))

  declare(defineTool({
    name: 'render',
    description: describe('render'),
    input: v.strictObject({
      candidates: v.optional(v.pipe(v.array(refInput), v.minLength(1), v.maxLength(16))), sources: v.optional(v.pipe(v.array(refInput), v.maxLength(8))), baselines: v.optional(v.boolean()),
      prompts: v.optional(v.pipe(v.array(v.union([v.string(), v.pipe(v.number(), v.integer())])), v.minLength(1), v.maxLength(merge.promptsMax))), wait: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      if (!experiment.engine) return failed('This architecture has no image engine, so it has no test renders.')
      if (!experiment.tests.prompts.length) return failed('Set the test prompts first (set_prompts): a render needs a prompt.')
      const candidates = data.candidates ? data.candidates.map((ref) => findCandidate(experiment, ref)) : [findCandidate(experiment, 'ready')]
      for (const candidate of candidates) if (candidate.status !== 'ready') return failed(`${candidate.name} is ${candidate.status}${candidate.error ? ` (${candidate.error})` : ''}: only a merged candidate renders.`)
      const columns: MergeTestColumn[] = candidates.map((item) => ({ kind: 'candidate', id: item.id }))
      // the sources run as themselves beside the candidates, so the pictures compare against what the merge started from
      const baselineSources = data.sources
        ? data.sources.map((ref) => findSource(experiment, ref))
        : data.baselines === false || experiment.mergeKind === 'lora' ? [] : feeding(experiment, 'model')
      for (const source of baselineSources) if (source.feeds === 'model') columns.push({ kind: 'source', id: source.id })
      const prompts = data.prompts ? data.prompts.map((ref) => findPrompt(experiment, ref)) : experiment.tests.prompts
      const kept = experiment.tests.columns
      const union = [...kept, ...columns.filter((column) => !kept.some((item) => sameColumn(item, column)))]
      await service.setTests(context.services, { id, prompts: experiment.tests.prompts, setup: experiment.tests.setup, columns: union })
      const before = await rendersOf(context)
      const activity = context.record({ kind: 'render', label: `Rendering ${prompts.length} test ${prompts.length === 1 ? 'prompt' : 'prompts'} on ${columns.length} ${columns.length === 1 ? 'column' : 'columns'}`, status: 'running', detail: null, imageId: null })
      try {
        await service.renderTests(context.services, { id, columns, prompts: prompts.map((item) => item.id) })
        const queued = newRenders(before, await rendersOf(context))
        const ids = queued.map((item) => item.id)
        cancelOnAbort(context, ids)
        if (data.wait === false) {
          context.update(activity, { status: 'done', detail: `${ids.length} queued` })
          return { output: { ok: true, queued: ids.length, note: 'Queued: they render in the background (a dropped candidate merges again first); go on with what does not need the pictures.' } }
        }
        const done = await settleRenders(context, ids)
        const fresh = await experimentOf(context)
        const complete = done.filter((item) => item.status === 'complete')
        context.update(activity, { status: complete.length ? 'done' : 'failed', label: `Rendered ${complete.length} of ${ids.length}`, detail: null, imageId: complete[0]?.id ?? null })
        const bad = done.filter((item) => item.status !== 'complete')
        return {
          output: {
            ok: true, rendered: complete.length, queued: ids.length,
            columns: columns.map((column) => columnLabel(fresh, column)), prompts: prompts.map((item) => experiment.tests.prompts.indexOf(item) + 1),
            renders: complete.map((item): JsonValue => ({ render: item.id, column: columnLabel(fresh, item.column), prompt: experiment.tests.prompts.findIndex((entry) => entry.prompt === item.prompt) + 1 })),
            ...(bad.length ? { failed: bad.map((item) => ({ column: columnLabel(fresh, item.column), status: item.status, error: item.error ? excerpt(item.error, 200) : null })) } : {}),
          },
        }
      } catch (error) {
        context.update(activity, { status: 'failed', detail: error instanceof Error ? error.message : String(error) })
        throw error
      }
    }),
  }))

  /** The render a call means: its id, or the column (candidate or source) at a prompt. */
  async function renderOf(experiment: MergeExperiment, renders: readonly MergeRender[], data: { render?: string; candidate?: string; source?: string; prompt?: string | number }): Promise<MergeRender> {
    if (data.render) {
      const found = findRender(renders, data.render)
      if (found.status !== 'complete') throw new Error(`Render ${found.id} is ${found.status}${found.error ? ` (${found.error})` : ''}: it has no picture yet.`)
      return found
    }
    const ref = data.candidate ?? data.source
    if (!ref || data.prompt === undefined) throw new Error('Name a render, or a candidate (or source) and a prompt number.')
    const column = findColumn(experiment, ref)
    const prompt = findPrompt(experiment, data.prompt)
    const found = renderFor(renders, experiment, column, prompt)
    if (!found) throw new Error(`${columnLabel(experiment, column)} has no finished render of prompt ${experiment.tests.prompts.indexOf(prompt) + 1}: render it first.`)
    return found
  }
  const where = { render: v.optional(refInput), candidate: v.optional(refInput), source: v.optional(refInput), prompt: v.optional(v.union([v.string(), v.pipe(v.number(), v.integer())])) }

  if (context.images) {
    declare(defineTool({
      name: 'look', locked: true,
      description: describe('look'),
      input: v.strictObject(where),
      run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
        try {
          const [experiment, renders] = [await experimentOf(context), await rendersOf(context)]
          const render = await renderOf(experiment, renders, data)
          const bytes = await service.renderPicture(context.services, { id, render: render.id })
          const record: Record<string, JsonValue> = {
            render: render.id, column: columnLabel(experiment, render.column), prompt: excerpt(render.prompt, 400), seed: render.seed,
            ...(render.score !== null ? { score: render.score } : {}), ...(render.note ? { note: render.note } : {}),
          }
          if (!bytes) return { output: { ...record, note: 'This render has no picture.' } }
          return { output: record, images: [pictureForModel(bytes, context.policies.agents.modelPictures)] }
        } catch (error) {
          context.signal.throwIfAborted()
          return failed(error instanceof Error ? error.message : String(error))
        }
      }),
    }))

    declare(defineTool({
      name: 'compare', locked: true,
      description: describe('compare'),
      input: v.strictObject({ prompt: v.union([v.string(), v.pipe(v.number(), v.integer())]), columns: v.pipe(v.array(refInput), v.minLength(2), v.maxLength(4)) }),
      run: ({ data, toolCallId }) => once(context, toolCallId, async (): Promise<AgentToolResult> => {
        try {
          const [experiment, renders] = [await experimentOf(context), await rendersOf(context)]
          const prompt = findPrompt(experiment, data.prompt)
          const shown: { label: string; render: MergeRender }[] = []
          const missing: string[] = []
          for (const ref of data.columns) {
            const column = findColumn(experiment, ref)
            const render = renderFor(renders, experiment, column, prompt)
            if (render) shown.push({ label: columnLabel(experiment, column), render })
            else missing.push(columnLabel(experiment, column))
          }
          if (shown.length < 2) return failed(`Fewer than two of these columns have a finished render of this prompt${missing.length ? ` (missing: ${missing.join(', ')})` : ''}: render them first.`)
          const images = []
          for (const item of shown) {
            const bytes = await service.renderPicture(context.services, { id, render: item.render.id })
            if (bytes) images.push(pictureForModel(bytes, context.policies.agents.modelPictures))
          }
          return {
            output: {
              ok: true, prompt: excerpt(prompt.prompt, 300), seed: prompt.seed, note: 'The pictures follow in this order, same prompt and seed.',
              order: shown.map((item, at): JsonValue => ({ picture: at + 1, column: item.label, render: item.render.id, ...(item.render.score !== null ? { score: item.render.score } : {}) })),
              ...(missing.length ? { missing } : {}),
            },
            images,
          }
        } catch (error) {
          context.signal.throwIfAborted()
          return failed(error instanceof Error ? error.message : String(error))
        }
      }),
    }))
  }

  declare(defineTool({
    name: 'rate',
    description: describe('rate'),
    input: v.strictObject({ ...where, rubric: v.optional(text(context.policies.images.judge.goalChars)) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      needEyes()
      const [experiment, renders] = [await experimentOf(context), await rendersOf(context)]
      // a candidate or source without a prompt is rated on every test prompt it has finished
      const many = !data.render && data.prompt === undefined && (data.candidate || data.source)
      const targets: MergeRender[] = many
        ? experiment.tests.prompts.map((prompt) => renderFor(renders, experiment, findColumn(experiment, (data.candidate ?? data.source)!), prompt)).filter((item): item is MergeRender => Boolean(item))
        : [await renderOf(experiment, renders, data)]
      if (!targets.length) return failed('There is nothing finished to rate there: render first.')
      const rated: JsonValue[] = []
      for (const [at, render] of targets.entries()) {
        const verdict = await rateRender(context, render, data.rubric ?? render.prompt)
        await service.setRenderScore(context.services, { id, render: render.id, score: verdict.score, note: verdictText(verdict) })
        context.record({ kind: 'rate', label: `Rated ${verdict.score}/10`, status: 'done', detail: verdict.verdict, imageId: render.id })
        rated.push({ render: render.id, column: columnLabel(experiment, render.column), prompt: experiment.tests.prompts.findIndex((entry) => entry.prompt === render.prompt) + 1, score: verdict.score, verdict: verdict.verdict, problems: verdict.problems.slice(0, 4), ...(targets.length === 1 ? { strengths: verdict.strengths, fixes: verdict.fixes } : {}) })
        if (targets.length > 1 && at === targets.length - 1) break
      }
      const scores = rated.map((item) => (item as { score: number }).score)
      return { output: { ok: true, rated: rated.length, mean: mean(scores), results: rated, ...(data.rubric ? { rubric: data.rubric } : {}) } }
    }),
  }))

  // ---- Analyses ----

  declare(defineTool({
    name: 'analyze',
    description: describe('analyze'),
    input: v.strictObject({
      action: v.optional(v.picklist(['run', 'read', 'list', 'cancel', 'delete'])), kind: v.optional(v.picklist(['compare', 'decompose', 'contribution'])), component: v.optional(component),
      members: v.optional(v.pipe(v.array(refInput), v.minLength(1), v.maxLength(12))), anchor: v.optional(refInput), base: v.optional(refInput),
      target: v.optional(refInput), parents: v.optional(v.pipe(v.array(refInput), v.minLength(1), v.maxLength(8))), candidate: v.optional(refInput),
      sample: v.optional(v.pipe(number, v.minValue(0.01), v.maxValue(1))), name: v.optional(text(limits.nameChars)),
      analysis: v.optional(refInput), detail: v.optional(v.picklist(['bands', 'blocks'])), band: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))), wait: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      const action = data.action ?? 'run'
      const analyses = experiment.analyses ?? []
      /** A finished analysis in words. */
      const describeOne = async (current: MergeExperiment, analysisId: string): Promise<AgentToolResult> => {
        const analysis = (current.analyses ?? []).find((item) => item.id === analysisId)
        if (!analysis) return failed('This analysis no longer exists.')
        if (analysis.status !== 'complete') return { output: { ok: analysis.status !== 'failed' && analysis.status !== 'cancelled', analysis: analysis.name, id: analysis.id, status: analysis.status, ...(analysis.progress ? { progress: `${analysis.progress.value}/${analysis.progress.max}` } : {}), ...(analysis.error ? { error: excerpt(analysis.error, 300) } : {}) } }
        const result = await service.analysisResult(context.services, { id, analysis: analysis.id })
        if (!result) return failed('The analysis finished but its result could not be read.')
        const words = analysisWords(current, analysis, result, data.detail ?? 'bands', data.band)
        return { output: { ok: true, analysis: analysis.name, id: analysis.id, kind: result.kind, summary: words.lines, ...(words.suggestions.length ? { suggestions: words.suggestions } : {}) } }
      }
      if (action === 'list') {
        return { output: { ok: true, analyses: analyses.map((item): JsonValue => ({ analysis: item.name, id: item.id, kind: item.spec.kind, status: item.status })) } }
      }
      if (action === 'read') return await describeOne(experiment, findAnalysis(experiment, data.analysis ?? 'latest').id)
      if (action === 'cancel' || action === 'delete') {
        const found = findAnalysis(experiment, data.analysis ?? 'latest')
        if (action === 'cancel') await service.cancelAnalysis(context.services, { id, analysis: found.id })
        else await service.deleteAnalysis(context.services, { id, analysis: found.id })
        return { output: { ok: true, [action === 'cancel' ? 'cancelled' : 'deleted']: found.name } }
      }
      if (!data.kind) return failed('Say which analysis: kind is compare, decompose or contribution.')
      if (!experiment.architecture) return failed('Add a model source first: the architecture comes from it.')
      const max = limit('analysesMax', 100)
      if (analyses.length >= max) return failed(`An experiment holds at most ${max} analyses: delete some first.`)
      const target = data.component ?? 'model'
      const letters = (refs: readonly string[]) => sourcesFor(experiment, refs, target).map((source) => source.id)
      const sample = data.sample ?? limit('analysisSample', 0.25)
      let spec: MergeAnalysisSpec
      let label: string
      if (data.kind === 'compare') {
        const members = data.members ? letters(data.members) : feeding(experiment, target).map((source) => source.id)
        const anchor = data.anchor ? letters([data.anchor])[0] : members[0]
        if (!members.includes(anchor)) members.unshift(anchor)
        if (members.length < 2) return failed('Compare needs at least two models that feed this component.')
        const base = data.base ? letters([data.base])[0] : null
        spec = { kind: 'compare', component: target, members, anchor, base, sample }
        label = `Compare ${members.join('·')}${base ? ` (base ${base})` : ''}`
      } else if (data.kind === 'decompose') {
        if (!data.target || !data.parents || !data.base) return failed('Decompose needs target (the model to explain), parents (the models it may be made from) and base (the model they all came from).')
        const [explained] = letters([data.target])
        const parents = letters(data.parents).filter((letter) => letter !== explained)
        const [base] = letters([data.base])
        if (!parents.length) return failed('Decompose needs at least one parent besides the target.')
        spec = { kind: 'decompose', component: target, target: explained, parents, base, sample }
        label = `Decompose ${explained} from ${parents.join('·')}`
      } else {
        const candidate = findCandidate(experiment, data.candidate ?? 'ready')
        if (candidate.status !== 'ready') return failed(`${candidate.name} is ${candidate.status}: only a merged candidate can be analyzed.`)
        const members = data.members ? letters(data.members) : feeding(experiment, target).map((source) => source.id)
        if (members.length < 2) return failed('Contribution needs at least two source models to compare the candidate against.')
        spec = { kind: 'contribution', component: target, candidate: candidate.id, members, sample }
        label = `${candidate.name} vs ${members.join('·')}`
      }
      const activity = context.record({ kind: 'analyze', label: `Analyzing: ${label}`, status: 'running', detail: null, imageId: null })
      try {
        const started = await service.startAnalysis(context.services, { id, name: data.name ?? label, spec })
        if (data.wait === false) {
          context.update(activity, { status: 'done', detail: 'queued' })
          return { output: { ok: true, analysis: started.name, id: started.id, status: started.status, note: 'Queued: it runs in the merge engine. analyze(action="read") answers when it is done.' } }
        }
        context.signal.addEventListener('abort', () => { void service.cancelAnalysis(context.services, { id, analysis: started.id }).catch(() => {}) }, { once: true })
        const done = await settleAnalysis(context, started.id)
        const fresh = await experimentOf(context)
        context.update(activity, { status: done?.status === 'complete' ? 'done' : 'failed', label: `Analyzed: ${label}`, detail: done?.error ?? null })
        return await describeOne(fresh, started.id)
      } catch (error) {
        context.update(activity, { status: 'failed', detail: error instanceof Error ? error.message : String(error) })
        throw error
      }
    }),
  }))

  // ---- XY plots and the optimizer ----

  /** What a spoken axis means on a recipe: the choice it names (checked against what the recipe offers) and its values. */
  function axisFrom(recipe: MergeRecipe, view: ArchitectureView, given: { kind: MergeAxis['kind']; target?: string; node?: string; values?: (number | string)[] }): { axis: MergeAxis; choice: AxisChoice } {
    const choices = axisChoices(recipe, view)
    const wantedNode = given.node?.trim().toLowerCase()
    const wantedTarget = given.target?.trim().toLowerCase() ?? null
    const matches = choices.filter((item) => item.kind === given.kind
      && (wantedNode === undefined || (item.node ?? '').toLowerCase() === wantedNode)
      && (wantedTarget === null ? item.target === null : (item.target ?? '').toLowerCase() === wantedTarget || item.label.toLowerCase().replace(/ blocks$/, '') === wantedTarget))
    if (!matches.length) {
      const same = choices.filter((item) => item.kind === given.kind)
      throw new Error(`The recipe offers no ${given.kind} axis${given.target ? ` "${given.target}"` : ''}${given.node ? ` on ${given.node}` : ''}. ${same.length ? `Offered: ${same.slice(0, 24).map((item) => `${item.target ?? 'no target'}${item.node ? ` on ${item.node}` : ''}`).join(', ')}.` : `Kinds offered: ${names([...new Set(choices.map((item) => item.kind))])}.`}`)
    }
    const nodes = new Set(matches.map((item) => item.node))
    if (nodes.size > 1) throw new Error(`The ${given.kind} axis${given.target ? ` "${given.target}"` : ''} exists on several operations (${[...nodes].join(', ')}): say which with node.`)
    const choice = matches[0]
    const values = (given.values ?? []).map((value) => choice.options || typeof value === 'number' ? value : Number.isFinite(Number(value)) ? Number(value) : value)
    if (choice.options) {
      const bad = values.filter((value) => !choice.options!.includes(String(value)))
      if (bad.length) throw new Error(`${choice.label}: ${bad.join(', ')} ${bad.length === 1 ? 'is' : 'are'} not offered. Options: ${choice.options.join(', ')}.`)
    } else {
      if (values.some((value) => typeof value !== 'number')) throw new Error(`${choice.label} takes numbers.`)
      const [low, high] = choice.range ?? [-Infinity, Infinity]
      const bad = values.filter((value) => (value as number) < low || (value as number) > high)
      if (bad.length) throw new Error(`${choice.label} runs from ${low} to ${high}; ${bad.join(', ')} ${bad.length === 1 ? 'is' : 'are'} outside it.`)
    }
    return { axis: { kind: choice.kind, node: choice.node, target: choice.target, values, label: choice.label }, choice }
  }

  const axisInput = v.strictObject({
    kind: v.picklist(AXIS_KINDS), target: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(80))), node: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))),
    values: v.pipe(v.array(v.union([v.number(), v.string()])), v.minLength(1), v.maxLength(9)),
  })

  /** The plot's grid in words: each cell's x and y value, its candidate and the mean score of its renders. */
  function plotRows(experiment: MergeExperiment, renders: readonly MergeRender[], plot: MergePlot): string[] {
    const rows: string[] = []
    for (const cell of plot.cells) {
      const candidate = experiment.candidates.find((item) => item.id === cell.candidate)
      const scored = renders.filter((item) => item.column.kind === 'candidate' && item.column.id === cell.candidate && item.score !== null && item.status === 'complete').map((item) => item.score!)
      const done = renders.filter((item) => item.column.kind === 'candidate' && item.column.id === cell.candidate && item.status === 'complete').length
      const at = `${plot.x.label} ${axisValueLabel(plot.x, plot.x.values[cell.x])}${plot.y ? `, ${plot.y.label} ${axisValueLabel(plot.y, plot.y.values[cell.y])}` : ''}`
      rows.push(`${at}: ${candidate ? `${candidate.name} ${candidate.status}` : 'no candidate'}, ${done} of ${plot.prompts.length} rendered${scored.length ? `, rated ${mean(scored)}/10 on ${scored.length}` : ''}`)
    }
    return rows
  }
  const plotOutput = (experiment: MergeExperiment, renders: readonly MergeRender[], plot: MergePlot): AgentToolResult => ({
    output: { ok: plot.status !== 'failed', plot: plot.name, id: plot.id, status: plot.status, ...(plot.error ? { error: excerpt(plot.error, 300) } : {}), cells: plotRows(experiment, renders, plot), note: 'Each cell is a candidate of its own (render ids by compare or look; its recipe is the base with the axis values applied).' },
  })

  declare(defineTool({
    name: 'plot',
    description: describe('plot'),
    input: v.strictObject({
      action: v.optional(v.picklist(['start', 'status', 'cancel', 'delete'])), plot: v.optional(refInput), name: v.optional(text(limits.nameChars)),
      x: v.optional(axisInput), y: v.optional(axisInput), base: v.optional(refInput), prompts: v.optional(v.pipe(v.array(v.union([v.string(), v.pipe(v.number(), v.integer())])), v.minLength(1), v.maxLength(merge.promptsMax))),
      wait: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      const action = data.action ?? 'start'
      if (action !== 'start') {
        const plot = findPlot(experiment, data.plot ?? 'latest')
        if (action === 'cancel') { await service.cancelPlot(context.services, { id, plot: plot.id }); return { output: { ok: true, cancelled: plot.name, note: 'Queued cells stop; the candidates already made stay.' } } }
        if (action === 'delete') { await service.deletePlot(context.services, { id, plot: plot.id }); return { output: { ok: true, deleted: plot.name, note: 'The plot goes; its candidates stay.' } } }
        return plotOutput(experiment, await rendersOf(context), plot)
      }
      if (!data.x) return failed('A plot needs an x axis: kind, target, values.')
      if (!experiment.engine) return failed('This architecture has no image engine, so a plot cannot render its cells.')
      if (!experiment.tests.prompts.length) return failed('Set the test prompts first (set_prompts): every cell renders them.')
      const baseCandidate = data.base ? findCandidate(experiment, data.base) : null
      if (baseCandidate && baseCandidate.status !== 'ready' && baseCandidate.status !== 'merging') return failed(`${baseCandidate.name} is ${baseCandidate.status}: a plot starts from a merged candidate or the working recipe.`)
      const recipe = baseCandidate?.recipe ?? recipeOf(experiment)
      const problems = validateRecipe(experiment, recipe)
      if (problems.length) return failed(`The recipe is not ready: ${problems.join('; ')}`)
      const view = viewOf(experiment, 'model')
      const x = axisFrom(recipe, view, data.x).axis
      const y = data.y ? axisFrom(recipe, view, data.y).axis : null
      const cells = x.values.length * (y?.values.length ?? 1)
      const max = limit('plotCellsMax', 49)
      if (cells > max) return failed(`A plot has at most ${max} cells (each one is a merge and its renders); this one has ${cells}.`)
      const prompts = (data.prompts ?? experiment.tests.prompts.map((_, at) => at + 1)).map((ref) => findPrompt(experiment, ref).id)
      const activity = context.record({ kind: 'plot', label: `Plotting ${x.label}${y ? ` × ${y.label}` : ''}: ${cells} cells`, status: 'running', detail: null, imageId: null })
      try {
        const started = await service.startPlot(context.services, { id, name: data.name ?? `${x.label}${y ? ` × ${y.label}` : ''}`, base: baseCandidate?.id ?? null, x, y, prompts })
        if (data.wait === false) {
          context.update(activity, { status: 'done', detail: `${cells} cells queued` })
          return { output: { ok: true, plot: started.name, id: started.id, cells, note: 'Cells merge and render in order in the background; plot(action="status") shows the grid.' } }
        }
        context.signal.addEventListener('abort', () => { void service.cancelPlot(context.services, { id, plot: started.id }).catch(() => {}) }, { once: true })
        const settled = await settlePlot(context, started.id)
        context.update(activity, { status: settled.plot?.status === 'failed' ? 'failed' : 'done', label: `Plotted ${cells} cells`, detail: settled.plot?.error ?? null })
        return settled.plot ? plotOutput(settled.experiment, settled.renders, settled.plot) : failed('The plot is gone.')
      } catch (error) {
        context.update(activity, { status: 'failed', detail: error instanceof Error ? error.message : String(error) })
        throw error
      }
    }),
  }))

  /** An optimizer run in words: where it stands, what the best found, and how the best score moved round by round. */
  function optimizationWords(experiment: MergeExperiment, run: MergeOptimization): AgentToolResult {
    const labels = run.dimensions.map((dimension) => `${dimension.kind} ${dimension.target}${dimension.node ? ` on ${dimension.node}` : ''}`)
    const scored = run.trials.filter((trial) => trial.score !== null)
    const best = run.trials.find((trial) => trial.candidate === run.best)
    const bestName = best ? experiment.candidates.find((item) => item.id === best.candidate)?.name ?? best.candidate : null
    const rounds = [...new Set(run.trials.map((trial) => trial.round))].sort((a, b) => a - b)
    let top = -Infinity
    const trend = rounds.map((round) => {
      const inRound = run.trials.filter((trial) => trial.round === round && trial.score !== null).map((trial) => trial.score!)
      if (inRound.length) top = Math.max(top, ...inRound)
      return `round ${round + 1}: best ${inRound.length ? n2(Math.max(...inRound)) : 'unscored'}, mean ${inRound.length ? n2(inRound.reduce((sum, value) => sum + value, 0) / inRound.length) : '-'}, best so far ${Number.isFinite(top) ? n2(top) : '-'}`
    })
    return {
      output: {
        ok: run.status !== 'failed', optimization: run.name, id: run.id, status: run.status, ...(run.error ? { error: excerpt(run.error, 300) } : {}), goal: excerpt(run.goal, 200),
        trials: `${scored.length} scored of ${run.trials.length} started, budget ${run.budget}, ${run.population} per round`,
        ...(best && bestName ? { best: `${bestName} scored ${best.score ?? '?'}/10 at ${labels.map((label, at) => `${label} ${n3(best.values[at])}`).join(', ')}` } : {}),
        rounds: trend,
        recent: run.trials.slice(-6).map((trial) => `${experiment.candidates.find((item) => item.id === trial.candidate)?.name ?? trial.candidate} (round ${trial.round + 1}): ${trial.status}${trial.score !== null ? ` ${trial.score}/10` : ''} at ${trial.values.map((value) => `${n3(value)}`).join(' / ')}${trial.note ? ` · ${excerpt(trial.note, 80)}` : ''}`),
        dimensions: labels,
      },
    }
  }

  declare(defineTool({
    name: 'optimize',
    description: describe('optimize'),
    input: v.strictObject({
      action: v.optional(v.picklist(['start', 'status', 'stop', 'apply', 'delete'])), run: v.optional(refInput), name: v.optional(text(limits.nameChars)), goal: v.optional(text(context.policies.images.judge.goalChars)),
      dimensions: v.optional(v.pipe(v.array(v.strictObject({
        kind: v.picklist(['band', 'block', 'element', 'param', 'input-weight']), target: v.pipe(v.string(), v.trim(), v.minLength(1), v.maxLength(80)), node: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(40))),
        min: v.optional(number), max: v.optional(number),
      })), v.minLength(1), v.maxLength(24))),
      budget: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))), population: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(32))),
      seed: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))), base: v.optional(refInput),
      prompts: v.optional(v.pipe(v.array(v.union([v.string(), v.pipe(v.number(), v.integer())])), v.minLength(1), v.maxLength(merge.promptsMax))), wait: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      const action = data.action ?? 'start'
      if (action !== 'start') {
        const found = findOptimization(experiment, data.run ?? 'latest')
        if (action === 'stop') { await service.stopOptimization(context.services, { id, optimization: found.id }); return { output: { ok: true, stopping: found.name, note: 'The trial in flight finishes, then the run reads cancelled. Its best stays.' } } }
        if (action === 'delete') { await service.deleteOptimization(context.services, { id, optimization: found.id }); return { output: { ok: true, deleted: found.name, note: 'The run goes; its candidates stay.' } } }
        if (action === 'apply') {
          if (!found.best) return failed('This run has no best trial yet.')
          await service.applyBest(context.services, { id, optimization: found.id })
          const after = await experimentOf(context)
          return { output: { ok: true, applied: found.name, recipe: after.recipe ? recipeSummary(after.recipe, after.sources) : null, note: 'The working recipe is now the best trial\'s. merge makes it a candidate of its own.' } }
        }
        return optimizationWords(experiment, found)
      }
      if (!data.goal) return failed('Say what the merge should look like (goal): the picture judge scores the renders against it.')
      if (!data.dimensions) return failed('Pick what to vary (dimensions): bands, blocks, elements, parameters or input weights.')
      if (!experiment.engine) return failed('This architecture has no image engine, so the optimizer cannot render trials.')
      if (!experiment.tests.prompts.length) return failed('Set the test prompts first (set_prompts): every trial renders them.')
      const baseCandidate = data.base ? findCandidate(experiment, data.base) : null
      const recipe = baseCandidate?.recipe ?? recipeOf(experiment)
      const problems = validateRecipe(experiment, recipe)
      if (problems.length) return failed(`The recipe is not ready: ${problems.join('; ')}`)
      const view = viewOf(experiment, 'model')
      const dimensions: MergeOptimizeDimension[] = data.dimensions.map((dimension) => {
        const { choice } = axisFrom(recipe, view, { kind: dimension.kind, target: dimension.target, node: dimension.node })
        const [low, high] = choice.range ?? [0, 1]
        const min = dimension.min ?? low
        const max = dimension.max ?? high
        if (!(max > min)) throw new Error(`${choice.label}: the maximum (${max}) must be above the minimum (${min}).`)
        return { kind: dimension.kind, node: choice.node, target: choice.target ?? dimension.target, min, max }
      })
      const budgetMax = limit('optimizeBudgetMax', 300)
      const budget = data.budget ?? Math.min(24, budgetMax)
      if (budget > budgetMax) return failed(`The budget is at most ${budgetMax} candidates.`)
      const prompts = (data.prompts ?? experiment.tests.prompts.slice(0, 3).map((_, at) => at + 1)).map((ref) => findPrompt(experiment, ref).id)
      const activity = context.record({ kind: 'optimize', label: `Searching: ${excerpt(data.goal, 60)}`, status: 'running', detail: null, imageId: null })
      try {
        const started = await service.startOptimization(context.services, {
          id, name: data.name ?? 'Optimizer run', goal: data.goal, prompts, dimensions, budget, population: data.population ?? Math.min(6, budget), seed: data.seed ?? Math.floor(Math.random() * 2_147_483_647), base: baseCandidate?.id ?? null,
        })
        if (!data.wait) {
          context.update(activity, { status: 'done', detail: `${budget} trials` })
          return { output: { ok: true, optimization: started.name, id: started.id, trials: budget, note: 'It runs in the background, one trial at a time (merge, render, judge). optimize(action="status") shows the rounds; stop it with action="stop".' } }
        }
        context.signal.addEventListener('abort', () => { void service.stopOptimization(context.services, { id, optimization: started.id }).catch(() => {}) }, { once: true })
        const done = await settleOptimization(context, started.id)
        const fresh = await experimentOf(context)
        context.update(activity, { status: done?.status === 'complete' ? 'done' : 'failed', label: `Searched ${done?.trials.length ?? 0} trials`, detail: done?.error ?? null })
        const run = fresh.optimizations?.find((item) => item.id === started.id)
        return run ? optimizationWords(fresh, run) : failed('The run is gone.')
      } catch (error) {
        context.update(activity, { status: 'failed', detail: error instanceof Error ? error.message : String(error) })
        throw error
      }
    }),
  }))

  // ---- Presets, exchange ----

  declare(defineTool({
    name: 'presets',
    description: describe('presets'),
    input: v.strictObject({
      action: v.optional(v.picklist(['list', 'save', 'apply', 'delete'])), name: v.optional(text(limits.nameChars)), preset: v.optional(refInput),
      component: v.optional(component), node: v.optional(refInput), input: v.optional(refInput),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      if (!experiment.architecture) return failed('Add a model source first: presets belong to an architecture.')
      const library = await service.readPresets(context.services)
      const mine = library.presets.filter((item) => item.architecture === experiment.architecture)
      const find = (ref: string) => {
        const wanted = ref.trim().toLowerCase()
        const found = mine.find((item) => item.id.toLowerCase() === wanted || item.name.toLowerCase() === wanted) ?? mine.filter((item) => item.name.toLowerCase().includes(wanted))[0]
        if (!found) throw new Error(`There is no saved preset "${ref}" for this architecture. ${mine.length ? `Saved: ${mine.map((item) => item.name).join(', ')}.` : 'None is saved yet.'}`)
        return found
      }
      const action = data.action ?? 'list'
      if (action === 'list') {
        const built = viewOf(experiment, 'model').presets
        return {
          output: {
            ok: true, built_in: built.map((item) => `${item.id}: ${item.hint}`),
            saved: mine.map((item) => `${item.name} (${item.component}): ${weightsWords(viewOf(experiment, item.component), item.weights).split('\n').slice(0, 4).join(' | ')}`),
          },
        }
      }
      if (action === 'delete') {
        const found = find(data.preset ?? data.name ?? '')
        await service.deletePreset(context.services, { preset: found.id })
        return { output: { ok: true, deleted: found.name } }
      }
      if (action === 'save') {
        if (!data.name) return failed('Name the preset (name).')
        const spot = spotOf(recipeOf(experiment), experiment, data)
        if (library.presets.length >= limit('presetsMax', 500) && !library.presets.some((item) => item.name === data.name)) return failed('The preset library is full: delete one first.')
        const saved = await service.savePreset(context.services, { name: data.name, architecture: experiment.architecture, component: spot.target, weights: spot.current })
        return { output: { ok: true, saved: saved.name, from: spot.where, weights: weightsWords(spot.view, spot.current) } }
      }
      const found = find(data.preset ?? data.name ?? '')
      const target = data.component ?? found.component
      if (found.component !== target) return failed(`${found.name} is a ${found.component.replace('_', ' ')} preset; it cannot go on the ${target.replace('_', ' ')}.`)
      let words = ''
      const result = await change((recipe) => {
        const spot = spotOf(recipe, experiment, { ...data, component: target })
        words = weightsWords(spot.view, found.weights)
        return spot.save(found.weights)
      })
      return plus(result, { applied: found.name, weights: words })
    }),
  }))

  declare(defineTool({
    name: 'import_recipe',
    description: describe('import_recipe'),
    input: v.strictObject({ text: v.pipe(v.string(), v.trim(), v.minLength(2), v.maxLength(200_000)) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const result = await service.importRecipe(context.services, { id, text: data.text })
      const after = await experimentOf(context)
      const problems = after.recipe ? validateRecipe(after, after.recipe) : []
      return {
        output: {
          ok: true, recipe: after.recipe ? recipeSummary(after.recipe, after.sources) : null,
          ...(result.added.length ? { added: result.added.map((item) => `${item.to} = ${item.name} (was ${item.from} in the recipe)`) } : {}),
          ...(result.warnings.length ? { warnings: result.warnings } : {}), ...(problems.length ? { problems } : {}),
          note: 'The working recipe is now the imported one.',
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'export_candidate',
    description: describe('export_candidate'),
    input: v.strictObject({ candidate: refInput }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const experiment = await experimentOf(context)
      const candidate = findCandidate(experiment, data.candidate)
      const exported = await service.exportCandidate(context.services, { id, candidate: candidate.id })
      return {
        output: {
          ok: true, candidate: candidate.name, recipe: excerpt(exported.recipe, 6000), recipe_chars: exported.recipe.length, workflow_chars: exported.workflow.length,
          note: 'The recipe (with the names and hashes of its sources) and the ComfyUI workflow that runs it are ready for the user to copy or download from the candidate\'s Export; you cannot hand them over yourself.',
        },
      }
    }),
  }))

  // ---- Activation traces and regions ----

  declare(defineTool({
    name: 'trace',
    description: describe('trace'),
    input: v.strictObject({ ...where, wait: v.optional(v.boolean()) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const [experiment, renders] = [await experimentOf(context), await rendersOf(context)]
      const render = await renderOf(experiment, renders, data)
      const label = columnLabel(experiment, render.column)
      if (render.trace?.status !== 'complete') {
        const activity = context.record({ kind: 'trace', label: `Tracing ${label}`, status: 'running', detail: null, imageId: render.id })
        try {
          if (render.trace?.status !== 'queued' && render.trace?.status !== 'running') await service.traceRender(context.services, { id, render: render.id })
          if (data.wait === false) {
            context.update(activity, { status: 'done', detail: 'queued' })
            return { output: { ok: true, render: render.id, column: label, status: 'queued', note: 'The picture is drawn again with the tracer inside the model, in the background. activations answers once it is done.' } }
          }
          context.signal.addEventListener('abort', () => { void service.cancelTrace(context.services, { id, render: render.id }).catch(() => {}) }, { once: true })
          const settled = await settleTraces(context, render.id)
          context.update(activity, { status: settled?.trace?.status === 'complete' ? 'done' : 'failed', label: `Traced ${label}`, detail: settled?.trace?.error ?? null })
          if (settled?.trace?.status !== 'complete') return failed(`The trace ${settled?.trace?.status ?? 'did not run'}${settled?.trace?.error ? `: ${settled.trace.error}` : ''}.`)
        } catch (error) {
          context.update(activity, { status: 'failed', detail: error instanceof Error ? error.message : String(error) })
          throw error
        }
      }
      const stored = await service.readTrace(context.services, { id, render: render.id })
      return {
        output: {
          ok: true, render: render.id, column: label, status: 'complete',
          ...(stored ? { modules: stored.header.modules.length, step_buckets: stored.header.buckets, grid: stored.header.grid, steps: stored.header.steps } : {}),
          note: 'activations ranks what works for the picture; segment finds a region first when only a feature matters.',
        },
      }
    }),
  }))

  declare(defineTool({
    name: 'segment',
    description: describe('segment'),
    input: v.strictObject({ render: refInput, phrase: text(120) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const renders = await rendersOf(context)
      const render = findRender(renders, data.render)
      if (render.status !== 'complete') return failed(`Render ${render.id} is ${render.status}: it has no picture yet.`)
      const activity = context.record({ kind: 'segment', label: `Outlining "${data.phrase}"`, status: 'running', detail: null, imageId: render.id })
      try {
        const queued = await service.segmentRender(context.services, { id, render: render.id, phrase: data.phrase })
        context.signal.addEventListener('abort', () => { void service.cancelTrace(context.services, { id, render: render.id }).catch(() => {}) }, { once: true })
        const settled = await settleTraces(context, render.id)
        const mask = settled?.masks?.find((item) => item.id === queued.mask)
        if (!mask) {
          context.update(activity, { status: 'failed', detail: 'nothing found' })
          return failed(`SAM found nothing for "${data.phrase}" in this picture (or the segmentation failed). Try plainer words for what is in the picture (look first), or leave the region out and work with the whole image.`)
        }
        const png = await service.readMask(context.services, { id, render: render.id, mask: mask.id })
        const raster = png ? decodePng(png) : null
        let covered = 0
        if (raster) {
          for (let at = 0; at < raster.width * raster.height; at++) if (raster.data[at * raster.channels] > 127) covered++
          covered /= raster.width * raster.height
        }
        context.update(activity, { status: 'done', label: `Outlined "${data.phrase}"`, detail: raster ? `${Math.round(covered * 100)}% of the picture` : null })
        return { output: { ok: true, render: render.id, mask: mask.id, phrase: mask.phrase, ...(raster ? { covers: `${Math.round(covered * 100)}% of the picture` } : {}), note: 'Use this region in activations and take_weights (mask).' } }
      } catch (error) {
        context.update(activity, { status: 'failed', detail: error instanceof Error ? error.message : String(error) })
        throw error
      }
    }),
  }))

  /** The region a call means on a render: its id or its phrase. */
  function maskOf(render: MergeRender, ref: string | undefined): string | null {
    if (!ref) return null
    const wanted = ref.trim().toLowerCase()
    const masks = render.masks ?? []
    const found = masks.find((item) => item.id.toLowerCase() === wanted) ?? masks.find((item) => item.phrase.toLowerCase() === wanted) ?? masks.find((item) => item.phrase.toLowerCase().includes(wanted))
    if (!found) throw new Error(`This render has no region "${ref}". ${masks.length ? `Its regions: ${masks.map((item) => `"${item.phrase}" (${item.id})`).join(', ')}.` : 'It has none: segment finds one.'}`)
    return found.id
  }
  /** The render a call compares against (its id, or a reference findRender knows), which must have a finished trace; null when none. */
  function baselineOf(renders: MergeRender[], ref: string | undefined): string | null {
    if (!ref) return null
    const found = findRender(renders, ref)
    if (found.trace?.status !== 'complete') throw new Error(`Render ${found.id} has no finished trace to compare with: trace it first.`)
    return found.id
  }
  const bucketInput = v.optional(v.pipe(v.number(), v.integer(), v.minValue(0)))

  declare(defineTool({
    name: 'activations',
    description: describe('activations'),
    input: v.strictObject({ render: refInput, mask: v.optional(refInput), baseline: v.optional(refInput), bucket: bucketInput, top: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(30))) }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const [experiment, renders] = [await experimentOf(context), await rendersOf(context)]
      const render = findRender(renders, data.render)
      if (render.trace?.status !== 'complete') return failed(`Render ${render.id} has no activation trace yet: trace it first.`)
      const mask = maskOf(render, data.mask)
      const baseline = baselineOf(renders, data.baseline)
      const found = await service.renderActivations(context.services, { id, render: render.id, mask, baseline, bucket: data.bucket ?? null })
      const view = viewOf(experiment, 'model')
      const top = data.top ?? 10
      const lines: string[] = []
      const band = (value: (block: string) => number | null) => view.bands.map((item) => {
        const values = item.blocks.map(value).filter((entry): entry is number => entry !== null)
        return values.length ? { label: item.label, value: values.reduce((sum, entry) => sum + entry, 0) / values.length } : null
      }).filter((entry): entry is { label: string; value: number } => entry !== null)
      if (found.region) {
        const region = found.region
        const excess = (block: string) => region.blocks[block] ? region.blocks[block].inside - region.blocks[block].outside : null
        const blocks = view.blocks.filter((item) => region.blocks[item.id]).sort((a, b) => (excess(b.id) ?? 0) - (excess(a.id) ?? 0))
        lines.push(`Region "${renders.find((item) => item.id === render.id)?.masks?.find((item) => item.id === mask)?.phrase ?? mask}"${found.bucket !== null ? `, step bucket ${found.bucket}` : ', all steps'}. inside and outside are the mean work per picture cell in and out of the region, each module against its own average over the picture (1 = average); share = inside / (inside + outside), 0.5 means no more work in the region than elsewhere.`)
        lines.push(`By band (mean share): ${band((block) => region.blocks[block]?.share ?? null).map((entry) => `${entry.label} ${Math.round(entry.value * 100)}%`).join(', ')}`)
        lines.push(`Blocks that work most for the region: ${blocks.slice(0, top).map((item) => `${item.id} (inside ${n3(region.blocks[item.id].inside)}, outside ${n3(region.blocks[item.id].outside)}, share ${Math.round(region.blocks[item.id].share * 100)}%)`).join('; ')}`)
        lines.push(`Cells (block.element) that do most beyond the rest of the picture: ${found.ranked.slice(0, top).map((item) => {
          const stats = region.cells[item.block]?.[item.element]
          return `${item.block}.${item.element} (score ${n2(item.score)}${stats ? `, share ${Math.round(stats.share * 100)}%` : ''})`
        }).join('; ')}`)
      } else if (found.baseline) {
        const cells = found.cells
        const other = renders.find((item) => item.id === found.baseline)
        const times = (value: number) => `×${value >= 10 ? Math.round(value) : n2(value)}`
        const blocks = view.blocks.filter((item) => cells.blocks[item.id]).sort((a, b) => cells.blocks[b.id].relative - cells.blocks[a.id].relative)
        lines.push(`Against render ${found.baseline}${other ? ` (${columnLabel(experiment, other.column)}, "${other.prompt.slice(0, 60)}")` : ''}${found.bucket !== null ? `, step bucket ${found.bucket}` : ', all steps'}. ×N is how hard this trace works against the baseline's same cell: above 1 this model or picture works harder there, below 1 less. Cells far above 1 are what makes this one different: take those.`)
        lines.push(`By band (mean ratio): ${band((block) => cells.blocks[block]?.relative ?? null).map((entry) => `${entry.label} ${times(entry.value)}`).join(', ')}`)
        lines.push(`Blocks working harder than the baseline: ${blocks.filter((item) => cells.blocks[item.id].relative > 1).slice(0, top).map((item) => `${item.id} ${times(cells.blocks[item.id].relative)}`).join('; ') || 'none'}`)
        lines.push(`Blocks working less: ${[...blocks].reverse().filter((item) => cells.blocks[item.id].relative < 1).slice(0, Math.min(top, 5)).map((item) => `${item.id} ${times(cells.blocks[item.id].relative)}`).join('; ') || 'none'}`)
        lines.push(`Cells (block.element) most above the baseline: ${found.ranked.filter((item) => item.score > 0).slice(0, top).map((item) => `${item.block}.${item.element} ${times(cells.cells[item.block]?.[item.element]?.relative ?? 1)}`).join('; ') || 'none'}`)
      } else {
        const cells = found.cells
        const blocks = view.blocks.filter((item) => cells.blocks[item.id]).sort((a, b) => cells.blocks[b.id].relative - cells.blocks[a.id].relative)
        lines.push(`Whole picture${found.bucket !== null ? `, step bucket ${found.bucket}` : ', all steps'}. ×N is a cell's energy against the same element's average over the blocks (a block's against the average block); later blocks always work harder on every picture, so these mostly show how the model is built. For what is specific to this model, compare with the same prompt on another model (baseline); for one part of the picture, use a region (mask).`)
        lines.push(`By band (mean): ${band((block) => cells.blocks[block]?.relative ?? null).map((entry) => `${entry.label} ×${n2(entry.value)}`).join(', ')}`)
        lines.push(`Hardest-working blocks: ${blocks.slice(0, top).map((item) => `${item.id} ×${n2(cells.blocks[item.id].relative)} (gain ${n3(cells.blocks[item.id].gain)})`).join('; ')}`)
        lines.push(`Hardest-working cells (block.element): ${found.ranked.slice(0, top).map((item) => `${item.block}.${item.element} ×${n2(cells.cells[item.block]?.[item.element]?.relative ?? 0)}`).join('; ')}`)
      }
      return { output: { ok: true, render: render.id, ...(mask ? { mask } : {}), ...(baseline ? { baseline } : {}), buckets: (await service.readTrace(context.services, { id, render: render.id }))?.header.buckets ?? null, summary: lines, note: 'take_weights turns this into weights for the merge (same render, mask and baseline).' } }
    }),
  }))

  declare(defineTool({
    name: 'take_weights',
    description: describe('take_weights'),
    input: v.strictObject({
      render: refInput, mask: v.optional(refInput), baseline: v.optional(refInput), bucket: bucketInput, node: v.optional(refInput), into: v.optional(v.picklist(['input', 'matrix', 'new_operation'])),
      top: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(2000))), threshold: v.optional(v.pipe(number, v.minValue(0), v.maxValue(1))),
      value: v.optional(number), rest: v.optional(number), soft: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const [experiment, renders] = [await experimentOf(context), await rendersOf(context)]
      const render = findRender(renders, data.render)
      if (render.trace?.status !== 'complete') return failed(`Render ${render.id} has no activation trace yet: trace it first.`)
      const mask = maskOf(render, data.mask)
      const baseline = baselineOf(renders, data.baseline)
      const weights = await service.takeWeights(context.services, { id, render: render.id, mask, baseline, bucket: data.bucket ?? null, top: data.top ?? null, threshold: data.threshold ?? null, value: data.value ?? 1, rest: data.rest ?? 0, soft: data.soft })
      const rest = data.rest ?? 0
      const taken = Object.entries(weights.matrix).flatMap(([block, row]) => Object.entries(row).filter(([, alpha]) => Math.abs(alpha - rest) > 1e-6).map(([element]) => `${block}.${element}`))
      if (!taken.length) return failed('Nothing stands out in that trace to take: lower threshold, raise top, or use another region.')
      let words = ''
      let into = ''
      const sourceId = render.column.kind === 'source' ? render.column.id : null
      const result = await change((recipe, current) => {
        if (recipe.kind === 'lora') throw new Error('Activation weights go into a model merge, not a LoRA merge.')
        const { value, op } = operationIn(recipe, 'model', data.node)
        const inputAt = sourceId ? op.inputs.findIndex((item) => item.ref === sourceId) : -1
        const way = data.into ?? (inputAt >= 0 ? 'input' : sourceId ? 'new_operation' : 'matrix')
        if (way === 'input' && inputAt < 0) throw new Error(`${sourceId ?? 'This render'} is not an input of ${op.id}${sourceId ? ` (its inputs: ${names(op.inputs.map((item) => item.ref))})` : '; a candidate is not an input'}: use into="matrix" or into="new_operation".`)
        if (way === 'new_operation' && !sourceId) throw new Error('A merged candidate cannot be a new input: only a source model can be transplanted. Use into="matrix" to set this operation\'s weights from the candidate\'s trace.')
        const view = viewOf(current, 'model')
        words = weightsWords(view, weights)
        if (way === 'input') {
          into = `the curve of input ${sourceId} on ${op.id}`
          return spotOf(recipe, current, { node: op.id, input: sourceId! }).save(weights)
        }
        if (way === 'matrix') {
          into = `the α grid of ${op.id}`
          return spotOf(recipe, current, { node: op.id }).save(weights)
        }
        // a new weighted sum of the current result and the source, α = 1 where the source works, `rest` elsewhere
        const source = sourcesFor(current, [sourceId!], 'model')[0]
        const graph = toGraph(value, current.sources)
        const max = limit('graphNodesMax', 24)
        if (graph.nodes.length >= max) throw new Error(`A graph holds at most ${max} operations.`)
        if (!graph.output) throw new Error('The recipe has no result to transplant into yet: set the inputs first.')
        const added = addOperation(graph, 'weighted_sum', view)
        const next = setOutput(setOperation(added.graph, added.id, {
          label: `Take ${source.id} where it works`, base: null, weights,
          inputs: [{ ref: graph.output, weight: 1, weights: null }, { ref: source.id, weight: 1, weights: null }],
        }), added.id)
        into = `a new weighted_sum ${added.id} over ${graph.output} and ${source.id}, now the result`
        return withComponent(recipe, 'model', next)
      })
      const sample = taken.slice(0, 12)
      return plus(result, { taken: `${taken.length} cells${taken.length > sample.length ? `, among them ${sample.join(', ')}` : `: ${sample.join(', ')}`}`, into, weights: words })
    }),
  }))

  // ---- Save form, scouting and status ----

  declare(defineTool({
    name: 'fill_save_form',
    description: describe('fill_save_form'),
    input: v.strictObject({
      candidate: refInput, name: text(limits.nameChars), version: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.nameChars))),
      description: v.pipe(v.string(), v.trim(), v.maxLength(limits.descriptionChars)),
      triggers: v.pipe(v.array(text(limits.tagChars)), v.maxLength(limits.tagCount)), tags: v.pipe(v.array(text(limits.tagChars)), v.maxLength(limits.tagCount)),
      base_model: v.optional(v.pipe(v.string(), v.trim(), v.maxLength(limits.nameChars))), nsfw: v.optional(v.boolean()),
      text_encoder: v.optional(v.boolean()), vae: v.optional(v.boolean()), lora_rank: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(merge.loraRankMax))),
      previews: v.pipe(v.array(refInput), v.maxLength(4)), fast_copy: v.optional(v.boolean()),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      const [experiment, renders] = [await experimentOf(context), await rendersOf(context)]
      const candidate = findCandidate(experiment, data.candidate)
      if (candidate.status !== 'ready') return failed(`${candidate.name} is ${candidate.status}: only a merged candidate can be saved.`)
      if (candidate.saved) return failed(`${candidate.name} is saved already; merge a new candidate to change it.`)
      const previews: string[] = []
      for (const ref of data.previews) {
        const render = findRender(renders, ref)
        if (render.status !== 'complete') return failed(`Preview "${ref}" is not a finished render.`)
        if (!previews.includes(render.id)) previews.push(render.id)
      }
      const recipe = candidate.recipe
      const baseSource = experiment.sources.find((source) => source.id === baseSourceId(recipe.model)) ?? experiment.sources[0]
      const form: MergeSaveForm = {
        candidate: candidate.id, name: data.name, version: data.version ?? '', description: data.description, triggerWords: data.triggers, tags: data.tags,
        baseModel: data.base_model ?? baseSource?.family ?? '', nsfw: data.nsfw ?? false,
        parts: { model: recipe.kind === 'model', textEncoder: data.text_encoder ?? (recipe.textEncoder.mode === 'merge' || recipe.textEncoder.mode === 'graph'), vae: data.vae ?? (recipe.vae.mode === 'merge' || recipe.vae.mode === 'graph'), lora: data.lora_rank ? { rank: data.lora_rank } : recipe.kind === 'lora' ? { rank: recipe.lora?.rank ?? 64 } : null },
        previews, fastCopy: data.fast_copy ?? experiment.saveForm?.fastCopy ?? false,
      }
      await service.fillSaveForm(context.services, { id, form })
      return { output: { ok: true, candidate: candidate.name, form: { name: form.name, version: form.version, triggers: form.triggerWords, tags: form.tags, previews: previews.length, parts: Object.entries(form.parts).filter(([, on]) => on).map(([part]) => part) }, note: 'The form is filled. The user opens Save to check it and save: you cannot save.' } }
    }),
  }))

  scout.register(context)

  declare(defineTool({
    name: 'status',
    description: describe('status'),
    input: v.strictObject({
      goal: v.optional(text(limits.nameChars * 2)), steps: v.optional(v.pipe(v.array(text(limits.nameChars * 2)), v.maxLength(24))),
      step: v.optional(v.pipe(v.number(), v.integer(), v.minValue(1))), state: v.optional(v.picklist(['todo', 'doing', 'done', 'skipped'])),
    }),
    run: ({ data, toolCallId }) => guarded(toolCallId, async () => {
      if (data.step !== undefined && !data.state) return failed('Mark a step with state: todo, doing, done or skipped.')
      const experiment = await experimentOf(context)
      const previous = experiment.status
      let steps = data.steps ? data.steps.map((step) => ({ text: step, done: false })) : previous?.steps ?? []
      if (data.step !== undefined) {
        if (data.step > steps.length) return failed(`The checklist has ${steps.length} steps.`)
        // the page's checklist has done and not done: skipped counts as done, doing and todo as not yet
        steps = steps.map((step, at) => at === data.step! - 1 ? { ...step, done: data.state === 'done' || data.state === 'skipped' } : step)
      }
      const status = { goal: data.goal ?? previous?.goal ?? '', steps }
      await service.setStatus(context.services, { id, status })
      return { output: { ok: true, goal: status.goal, steps: status.steps.map((step, at) => `${at + 1}. ${step.done ? 'done' : 'todo'}: ${step.text}`) } }
    }),
  }))
}

/** The merge agent's toolset (agent doc `toolsets/model-merge`; the profile `merge-exp` is in profile.ts). */
export const modelMerge: Toolset = {
  id: 'model-merge',
  instructions: async (context) => {
    const experiment = await experimentOf(context)
    const inference = inferenceOf(context)
    return context.docs.render(DOC, 'Instructions', {
      images: context.images, generation: generationGuide(inference, context.docs), engine: experiment.engine ?? '', renders: experiment.engine !== null,
      line: lineTitle(engineLines(context.docs.prompting), `${inference.engine}:${inference.preset.id}`),
      sweep_max: String(context.policies.studio.merge.sweepMax), test_prompts: String(context.policies.studio.merge.testPrompts),
    })
  },
  register,
  subagents: scout.subagents,
}
