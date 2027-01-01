import type { AgentDocs } from '../../lib/agent-docs/docs'
import { type ActiveImageEngine, type ActiveImageInference, type ActiveLora, engineSizes, type ImageInferenceConfig, inferenceEngines, type ModelDocs, predictionFactsOf, resolveImageInference } from '../../lib/image-inference/config'
import { weightroom } from '../weightroom/client'
import { imageModelCatalog } from './catalog'
import { imageInferenceStore, type ImageInferenceStore } from './config-store'
import { modelDocsFor, type ModelDocsOptions, type ModelDocsWithSizes, shortModelDocs } from './model-docs'
import { applyLoraPolicy, cardFormOf, type CardForm } from '../../lib/image-inference/agent-use'
import { createImageLearningSchema, IMAGE_LEARNING_DOCUMENT, learnedRulesFor, type ImageLearnedRules } from '../../lib/image-inference/learning'
import { settingsEngine } from '../settings-engine/service'
import { readPolicies } from '../policies/store'
import * as v from 'valibot'
import { loadWorkflow } from '../comfy/workflows'
import { isVirtualModelName, resolveVirtualModel, type VirtualModelResolution } from './virtual-models'

/**
 * The image inference an agent runs with right now: its config in the open
 * workspace, resolved against what weightroom has installed for the engines it
 * uses and the agent docs' prompting (the model's family picks the preset; the
 * LoRA brings its trigger words and its docs: the model page's usage text and
 * example prompts).
 */
export type ActiveDeps = {
  store: Pick<ImageInferenceStore, 'get'>
  catalog: typeof imageModelCatalog
  /** A model's or LoRA's docs and sizes by weightroom model id; without it the agent gets names and trigger words only. `page: false` reads the record alone (no card or gallery page). */
  modelDocs?: (id: string, policies: AgentDocs['policies']['models'], options?: ModelDocsOptions) => Promise<ModelDocsWithSizes | null>
  /** The workspace's rules for single models and LoRAs (workspace/image-learning); null when there are none to read. */
  learned?: () => Promise<ImageLearnedRules | null>
  /** A workflow's own sampling defaults (sampler, scheduler, cfg…), which runs use where the preset sets none. */
  workflowSampling?: (workflow: string) => Promise<Record<string, string | number>>
  /** The parameter names a workflow declares; one declaring `sigmas` plans its exact step schedule from the recipe, one declaring `scheduler` takes the recipe's named scheduler, sampler, cfg and steps, one declaring `negative` is sent the negative prompt (plan.ts `withNegative`). */
  workflowParameters?: (workflow: string) => Promise<string[]>
}

/** The sampling parameters a workflow declares defaults for (steps follow the steps setting, not the workflow). */
const SAMPLING_KEYS = ['sampler', 'scheduler', 'cfg', 'guidance']

async function workflowSampling(workflow: string): Promise<Record<string, string | number>> {
  const definition = await loadWorkflow(workflow)
  return Object.fromEntries(Object.entries(definition.parameters)
    .filter(([key, spec]) => SAMPLING_KEYS.includes(key) && (typeof spec.default === 'string' || typeof spec.default === 'number'))
    .map(([key, spec]) => [key, spec.default as string | number]))
}

async function workflowParameters(workflow: string): Promise<string[]> {
  return Object.keys((await loadWorkflow(workflow)).parameters)
}

const defaults: ActiveDeps = { store: imageInferenceStore, catalog: imageModelCatalog, modelDocs: (id, policies, options) => modelDocsFor(weightroom(), id, policies, undefined, options), workflowSampling, workflowParameters,
  learned: async () => {
    try { return v.parse(createImageLearningSchema(await readPolicies()), (await settingsEngine.read('workspace', IMAGE_LEARNING_DOCUMENT)).value) as ImageLearnedRules } catch { return null }
  },
}

export async function activeImageInference(profileId: string, docs: Pick<AgentDocs, 'prompting' | 'policies'>, deps: ActiveDeps = defaults): Promise<ActiveImageInference> {
  const config = await deps.store.get(profileId)
  return resolveActiveImageInference(config, docs, deps)
}

/**
 * Resolve an explicit configured choice through the same catalogs and LoRA docs as agent profiles (a profile's saved one,
 * or a feature's own, such as an image session's effective setup).
 */
export async function resolveActiveImageInference(configured: ImageInferenceConfig, docs: Pick<AgentDocs, 'prompting' | 'policies'>, deps: Omit<ActiveDeps, 'store'> = defaults): Promise<ActiveImageInference> {
  // the one place a run's LoRAs are put together: under the agent's `none` policy every LoRA is dropped here (agent-use.ts)
  const config = applyLoraPolicy(configured)
  const catalogs = new Map(await Promise.all(inferenceEngines(config).map(async (engine) => [engine, await deps.catalog(engine)] as const)))
  const resolved = resolveImageInference(config, (engine) => catalogs.get(engine) ?? null, docs.prompting, docs.policies.validation.loraStrength)
  // what runs send: the preset's sampling over the workflow's own defaults (generation from its generate workflow, edits from the edit one)
  const filled = async <T extends ActiveImageEngine>(choice: T, workflow: string | undefined): Promise<T> => deps.workflowSampling && workflow
    ? { ...choice, sampling: { ...await deps.workflowSampling(workflow), ...choice.preset.sampling } }
    : choice
  // the choice's workflows that declare `sigmas` (generation, or the edit and frame-keeping edit workflows), those that run
  // a named scheduler instead (`scheduler` without `sigmas`), those that extend on a canvas of their own (`offset_x`), those that
  // take a negative prompt and those that encode BREAK chunk by chunk (`negative_breaks`); generation's include its control and
  // detail workflows, so a control run or a detail redraw is sent its negative prompt too
  const withSchedules = async <T extends ActiveImageEngine>(choice: T, workflows: (string | undefined)[]): Promise<T> => {
    if (!deps.workflowParameters) return choice
    const names = await Promise.all(workflows.filter((name): name is string => !!name).map(async (name) => [name, await deps.workflowParameters!(name)] as const))
    const declaring = (parameter: string) => names.filter(([, parameters]) => parameters.includes(parameter)).map(([name]) => name)
    const sigmaWorkflows = declaring('sigmas'), canvasWorkflows = declaring('offset_x'), negativeWorkflows = declaring('negative'), breakWorkflows = declaring('negative_breaks')
    const schedulerWorkflows = declaring('scheduler').filter((name) => !sigmaWorkflows.includes(name))
    return {
      ...choice, ...(sigmaWorkflows.length ? { sigmaWorkflows } : {}), ...(schedulerWorkflows.length ? { schedulerWorkflows } : {}), ...(canvasWorkflows.length ? { canvasWorkflows } : {}),
      ...(negativeWorkflows.length ? { negativeWorkflows } : {}), ...(breakWorkflows.length ? { breakWorkflows } : {}),
    }
  }
  const editing = resolved.edit.definition.editing
  const generation = await withSchedules(await filled(resolved, resolved.definition.workflows.generate), [resolved.definition.workflows.generate, resolved.definition.control?.workflow, resolved.definition.detail?.workflow])
  const editChoice = await withSchedules(await filled(resolved.edit, resolved.edit.definition.workflows.edit), [resolved.edit.definition.workflows.edit, editing.mode === 'instruction' ? editing.keepFrameWorkflow ?? undefined : undefined, resolved.edit.definition.control?.editWorkflow])
  // A virtual model (a Merge Exp candidate) runs as the model it is made on: its sizes, sampling and preset are the base's, `model.name` stays
  // the virtual name and `merge` carries what the workflow needs. One that no longer exists makes the choice invalid. Nothing here for ordinary names.
  const virtualNames = [...new Set([generation.model.name, editChoice.model.name].filter((name): name is string => isVirtualModelName(name)))]
  const resolutions = new Map(await Promise.all(virtualNames.map(async (name) => [name, await resolveVirtualModel(name)] as const)))
  const virtualize = <T extends ActiveImageEngine>(choice: T): T => {
    const name = choice.model.name
    if (!name || !virtualNames.includes(name)) return choice
    const found: VirtualModelResolution | null = resolutions.get(name) ?? null
    if (!found) return { ...choice, invalid: [...(choice.invalid ?? []), { field: 'model', name, reason: 'This merge candidate no longer exists.' }] }
    const { id: _id, ...model } = choice.model
    // the model it is made on decides its prediction too, as it decides its sizes and sampling (the base's own record)
    const base = catalogs.get(choice.engine)?.models.find((option) => option.name === found.base)
    return { ...choice, model: { ...model, title: found.title, ...(base ? predictionFactsOf(base) : {}) }, merge: { base: found.base, parameters: found.parameters, worker: found.worker, title: found.title } }
  }
  const active: ActiveImageInference = { ...virtualize(generation), edit: virtualize(editChoice) }
  // the Weightroom record a choice's docs, sizes and sampling come from: the model's own, or a virtual model's base
  const modelIdOf = (choice: ActiveImageEngine) => choice.merge ? catalogs.get(choice.engine)?.models.find((option) => option.name === choice.merge!.base)?.id : choice.model.id
  const learned = await deps.learned?.() ?? null
  const withRules = <T extends ActiveImageEngine>(choice: T): T => {
    const modelRules = learnedRulesFor(learned, choice.engine, 'model', choice.model.name)
    return {
      ...choice,
      model: modelRules.length ? { ...choice.model, learned: modelRules } : choice.model,
      loras: choice.loras.map((lora) => {
        const rules = learnedRulesFor(learned, choice.engine, 'lora', lora.name)
        return rules.length ? { ...lora, learned: rules } : lora
      }),
    }
  }
  const docsFor = deps.modelDocs
  if (!docsFor) return attachRules(active, withRules)
  // the agent's card forms: `off` reads no page (the record alone, for sizes and sampling), `short` the short form of a page
  const modelForm: CardForm = cardFormOf(config.agent?.modelCard)
  const loraForm: CardForm = cardFormOf(config.agent?.loraCards)
  const cardOf = (page: ModelDocs, form: CardForm): ModelDocs => form === 'short' ? shortModelDocs(page) : page
  const withModelDocs = async (choice: ActiveImageEngine): Promise<ActiveImageEngine['model']> => {
    if (modelForm === 'off') return choice.model
    const id = modelIdOf(choice)
    const found = id ? await docsFor(id, docs.policies.models) : null
    const own = choice.merge ? resolutions.get(choice.model.name ?? '')?.docs : null
    const page = own ?? found?.docs
    return page ? { ...choice.model, docs: cardOf(page, modelForm) } : choice.model
  }
  // Only the model (not LoRAs) carries sizes: that is what a run needs to pick a width/height. It also brings its
  // sampling recipe and profile; a LoRA brings its own (a turbo LoRA's recipe leads the run).
  // sizes as the choice's engine runs them by default (at most its `performance.megapixels`)
  const infoFor = async (choice: ActiveImageEngine): Promise<Pick<ActiveImageEngine, 'sizes' | 'modelSampling' | 'profile'>> => {
    const id = modelIdOf(choice)
    const found = id ? await docsFor(id, docs.policies.models, { page: modelForm !== 'off' }) : null
    // the engine's standard model before it is installed has no record: its family's sizes and its table sampling (the catalog carries both)
    // plan the first run, which fetches it
    const standard = catalogs.get(choice.engine)?.standardModel
    const standing = !id && standard && !standard.installed && standard.name === choice.model.name ? standard : null
    const sizes = found?.sizes ?? standing?.sizes ?? null
    // The MOSS SFT card's example is 1024², but its own guide recommends 1 to 2 MP; 1344×1024 (1.38 MP) is the default a
    // fresh Make session gets. A fine-tune with sizes of its own keeps them.
    const chosen = choice.engine === 'moss-image' && sizes && /moss_image_sft/i.test(choice.model.name ?? '') && sizes.native[0] === 1024 && sizes.native[1] === 1024
      ? { ...sizes, native: [1344, 1024] as [number, number], sizes: [[1344, 1024] as [number, number], ...sizes.sizes] }
      : sizes
    return { sizes: engineSizes(chosen, choice.definition), modelSampling: found?.sampling ?? standing?.sampling ?? null, profile: found?.profile ?? null }
  }
  const withLoraDocs = (loras: ActiveLora[]): Promise<ActiveLora[]> => Promise.all(loras.map(async (lora) => {
    // with its card `off` a LoRA's page is not read, but its own recipe and profile still shape its run
    const found = lora.id ? await docsFor(lora.id, docs.policies.models, { page: loraForm !== 'off' }) : null
    if (!found) return lora
    return { ...lora, ...(loraForm === 'off' ? {} : { docs: cardOf(found.docs, loraForm) }), sampling: found.sampling ?? null, profile: found.profile ?? null }
  }))
  const sameEdit = active.edit.engine === active.engine && active.edit.model.name === active.model.name
  const sameLoras = active.edit.loras === active.loras
  const [model, loras, info, editModel, editLoras, editInfo] = await Promise.all([
    withModelDocs(active), withLoraDocs(active.loras), infoFor(active),
    sameEdit ? null : withModelDocs(active.edit), sameLoras ? null : withLoraDocs(active.edit.loras), sameEdit ? null : infoFor(active.edit),
  ])
  return attachRules({
    ...active, model, loras, ...info,
    edit: { ...active.edit, model: sameEdit ? model : editModel!, loras: sameLoras ? loras : editLoras!, ...(sameEdit ? info : editInfo!) },
  }, withRules)
}

/** Generation and edits, each with the workspace's rules for its model and LoRA. */
function attachRules(active: ActiveImageInference, withRules: <T extends ActiveImageEngine>(choice: T) => T): ActiveImageInference {
  return { ...withRules(active), edit: withRules(active.edit) }
}
