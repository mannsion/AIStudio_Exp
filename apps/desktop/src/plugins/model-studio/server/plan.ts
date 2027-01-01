import type { AgentDocs } from '~/lib/agent-docs/docs'
import { resolveImageSize, type ActiveImageInference, type ImageInferenceConfig } from '~/lib/image-inference/config'
import { planGeneration } from '~/lib/image-inference/plan'
import { recipeNotes } from '~/lib/image-inference/recipe'
import type { AppPolicies } from '~/lib/policies/schema'
import { randomSeed } from '~/server/comfy/workflows'
import { FORGE_ENGINE } from '../domain/library'
import { forgeInferenceConfig, parseSetupSize } from '../domain/forge-setup'
import type { SetupLevel } from '~/lib/picture-setup'
import { runtimeSpecFor, type VirtualDraft } from '../domain/forge'
import type { Feature, ForgeRecipe, ForgeRenderTag, ForgeRuntimeSpec, ForgeSetup, RackLora } from '../contracts/types'
import type { ForgeRenderInit } from './context'

/**
 * Plans for Model Studio's runs: the engine a session's setup resolves to, the `qwen-image-forge` parameters of a render
 * (the shared planGeneration, recipe and size code, so a forge render samples exactly as the same setup in Image
 * Scratchpad), the runtime spec of its rack, seeds, and the render records a request queues.
 */

/** The workflow every render and trace runs: the qwen-image generate workflow with the forge runtime in place of its LoRA chain. */
export const FORGE_WORKFLOW = 'qwen-image-forge'
/** The most feature masks one traced run takes (mask_1 … mask_8 of the workflow). */
export const FORGE_MASKS = 8

/** What planning needs from the app: the engine a configured choice resolves to, and the workspace's levels (loaded on use, as Image Edit's board setup does). */
export type PlanDeps = {
  resolve(config: ImageInferenceConfig, docs: Pick<AgentDocs, 'prompting' | 'policies'>): Promise<ActiveImageInference>
  /** The workspace's picture levels for an engine; none when left out. */
  workspace?(engine: string): Promise<SetupLevel[]>
}

export const defaultPlanDeps: PlanDeps = {
  resolve: async (config, docs) => (await import('~/server/image-inference/active')).resolveActiveImageInference(config, docs),
  workspace: async (engine) => (await import('~/server/picture-setup/workspace')).workspacePictureLevels(engine),
}

/**
 * A session's setup as the engine's configuration (domain/forge-setup.ts: its model, or the one it inherits, and its agent
 * fields). Steps are the run's own.
 */
export async function forgeInference(setup: ForgeSetup, docs: Pick<AgentDocs, 'prompting' | 'policies'>, deps: PlanDeps = defaultPlanDeps): Promise<ActiveImageInference> {
  return await deps.resolve({ ...forgeInferenceConfig(setup, await deps.workspace?.(FORGE_ENGINE) ?? []), steps: null }, docs)
}

export { parseSetupSize }

/** The size a setup renders at: its own, else the model's native size (a size is never substituted when none is known). */
export function setupSize(inference: ActiveImageInference, setup: ForgeSetup, dimensions: AppPolicies['images']['dimensions']): { width: number; height: number } {
  const label = inference.model.title ?? inference.model.name ?? inference.definition.label
  if (setup.size && !parseSetupSize(setup.size)) throw new Error(`The size "${setup.size}" is not a size like 1024x1024.`)
  return resolveImageSize(null, parseSetupSize(setup.size), inference.sizes, dimensions, label)
}

/** The `AIStudioForgeRuntime` spec of a render's rack (JSON), or of the draft it previews, with the tracer's settings when tracing. */
export function renderSpec(rack: readonly RackLora[], policies: AppPolicies, trace?: { features: readonly Pick<Feature, 'id'>[] }, draft?: VirtualDraft): ForgeRuntimeSpec {
  const spec = runtimeSpecFor(rack, draft)
  if (!trace) return spec
  const { stepBuckets, grid } = policies.studio.trace
  return { ...spec, trace: { buckets: stepBuckets, grid, features: trace.features.map((feature) => feature.id) } }
}

/** A planned `qwen-image-forge` run: its parameters (only those the workflow declares), the models it loads and the engine workflow whose support files it needs. */
export type PlannedForge = {
  workflow: typeof FORGE_WORKFLOW
  parameters: Record<string, string | number | boolean>
  /** Every loader name the run uses (model or its GGUF file, VAE and the rack's LoRAs), for the NSFW policy. */
  models: string[]
  /** The engine's own generate workflow: the run waits for its support files and model conversion (the forge workflow shares them). */
  support: string
  spec: ForgeRuntimeSpec
  /** Which level fixed the recipe (`recipe_basis`): recorded with the run's parameters, never submitted. */
  notes: Record<string, string>
}

/**
 * The parameters of one render. `declared` are the parameter names of the loaded `qwen-image-forge` workflow: what the
 * shared planner adds beyond them (the engine's LoRA chain, the run notes the recipe records) is left out. `trace`
 * adds the tracer's settings, its file name and the masks in feature order (the caller attaches the mask pictures). A draft's
 * preview (`recipe.draft`) runs `draft`, the draft as a virtual LoRA over the rack's source LoRAs.
 */
export function planRender(
  inference: ActiveImageInference, recipe: ForgeRecipe, policies: AppPolicies, declared: ReadonlySet<string>,
  trace?: { name: string; features: readonly Pick<Feature, 'id'>[] }, draft?: VirtualDraft,
): PlannedForge {
  const size = setupSize(inference, recipe.setup, policies.images.dimensions)
  const run = planGeneration(inference, {
    prompt: recipe.prompt, negative: recipe.negative, ...size, seed: recipe.seed,
    ...(recipe.setup.steps ? { steps: recipe.setup.steps } : {}),
  })
  if (recipe.draft && !draft) throw new Error('A draft preview needs its draft.')
  const spec = renderSpec(recipe.rack, policies, trace, draft)
  const parameters: PlannedForge['parameters'] = {}
  for (const [name, value] of Object.entries(run.parameters)) {
    if (declared.has(name) && (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean')) parameters[name] = value
  }
  // the setup's sampler is a choice of the session, over the preset's
  if (recipe.setup.sampler && declared.has('sampler')) parameters.sampler = recipe.setup.sampler
  parameters.forge = JSON.stringify(spec)
  if (trace) { parameters.trace = true; parameters.trace_name = trace.name }
  const models = [typeof parameters.model === 'string' ? parameters.model : '', typeof parameters.model_gguf === 'string' ? parameters.model_gguf : '', typeof parameters.vae === 'string' ? parameters.vae : '', ...spec.loras.map((lora) => lora.name)].filter(Boolean)
  return { workflow: FORGE_WORKFLOW, parameters, models, support: inference.definition.workflows.generate, spec, notes: recipeNotes(run.parameters) }
}

/** Seeds for `count` renders: those given first, then fresh random ones (none repeats within the request). */
export function seedsFor(count: number, given: readonly number[] = [], draw: () => number = randomSeed): number[] {
  const seeds = given.slice(0, count)
  const used = new Set(seeds)
  while (seeds.length < count) {
    const seed = draw()
    if (used.has(seed)) continue
    used.add(seed)
    seeds.push(seed)
  }
  return seeds
}

/** A render's short label: its seed and the rack it ran with. */
export function renderLabel(recipe: ForgeRecipe): string {
  const loras = recipe.rack.filter((lora) => !lora.muted && lora.strength !== 0)
  const names = loras.slice(0, 3).map((lora) => `${lora.name} ${lora.strength}`).join(', ')
  return `${names || 'No LoRAs'}${loras.length > 3 ? ` +${loras.length - 3}` : ''} · seed ${recipe.seed}`
}

/** The renders a request queues: the session's concept, setup and rack at this moment, one per seed. */
export function renderInits(
  session: { concept: { prompt: string; negative: string }; setup: ForgeSetup; rack: RackLora[] }, seeds: readonly number[], tags: readonly ForgeRenderTag[],
  id: () => string,
): ForgeRenderInit[] {
  return seeds.map((seed) => {
    const recipe: ForgeRecipe = { prompt: session.concept.prompt, negative: session.concept.negative, seed, setup: { ...session.setup }, rack: structuredClone(session.rack) }
    return { id: id(), recipe, label: renderLabel(recipe), tags: [...tags] }
  })
}
