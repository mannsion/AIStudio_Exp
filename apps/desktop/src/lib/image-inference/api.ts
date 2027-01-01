import { resources } from '~/lib/events/resources'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { ModelProfile } from '../../../../../infrastructure/weightroom/packages/core/src/profile'
import type { ModelSampling } from '../../../../../infrastructure/weightroom/packages/core/src/sampling'
import type { ModelSizes } from '../../../../../infrastructure/weightroom/packages/core/src/sizes'
import type { GateModel } from '../models-gate/types'
import type { ImageModelCatalog } from './catalog'
import { engineSizes, type ImageInferenceConfig } from './config'
import { engineRegistry } from '../engines'
import type { AppPolicies } from '../policies/schema'

/**
 * Server functions and queries for /config: an agent's image inference config
 * in the open workspace (it reads the workspace's settings, refreshed when they
 * change) and an engine's installed models from weightroom. The UI resolves the
 * two with `resolveImageInference`, as the server does for runs.
 */
const profileId = v.string()
const storeId = v.pipe(v.string(), v.uuid())

export const getImageInference = createServerFn({ method: 'POST' })
  .validator((value: { profileId: string; storeId: string }) => v.parse(v.strictObject({ profileId, storeId }), value))
  .handler(async ({ data }): Promise<ImageInferenceConfig> => {
    const { imageInferenceStore } = await import('~/server/image-inference/config-store')
    return imageInferenceStore.get(data.profileId, data.storeId)
  })

export const saveImageInference = createServerFn({ method: 'POST' })
  .validator((value: { profileId: string; storeId: string; config: ImageInferenceConfig; baseline: ImageInferenceConfig }) =>
    v.parse(v.strictObject({ profileId, storeId, config: v.unknown(), baseline: v.unknown() }), value) as { profileId: string; storeId: string; config: ImageInferenceConfig; baseline: ImageInferenceConfig })
  .handler(async ({ data }): Promise<ImageInferenceConfig> => {
    const { imageInferenceStore } = await import('~/server/image-inference/config-store')
    return imageInferenceStore.set(data.profileId, data.config, { storeId: data.storeId, baseline: data.baseline })
  })

export const getImageModelCatalog = createServerFn({ method: 'POST' })
  .validator((value: { engine: string }) => v.parse(v.strictObject({ engine: v.string() }), value))
  .handler(async ({ data }): Promise<ImageModelCatalog> => {
    const [{ imageModelCatalog }, { modelPolicyEnforcer }, { activeWorkspace }] = await Promise.all([
      import('~/server/image-inference/catalog'), import('~/server/models-policy/enforce'), import('~/server/workspaces/session'),
    ])
    // Follow the workspace's NSFW setting so pickers learn of a changed allowed set (library.changed).
    const storeId = activeWorkspace()?.storeId
    if (storeId) modelPolicyEnforcer.watch(storeId)
    const catalog = await imageModelCatalog(data.engine)
    // the browser learns only the loader names of what the NSFW setting hides (a saved choice of one reads "Hidden by the NSFW
    // setting"), never their titles, tags or trigger words
    return { ...catalog, blocked: (catalog.blocked ?? []).map((option) => ({ id: '', name: option.name, title: option.name, family: null, familyLabel: null, lineage: [], triggerWords: [], nsfw: true })) }
  })

/**
 * An engine's standard VAE in weightroom (the models gate's stage for it): its state and download
 * progress; `start` has weightroom download it when missing. Null for engines without one.
 */
export const standardVaeStatus = createServerFn({ method: 'POST' })
  .validator((value: { engine: string; start: boolean }) => v.parse(v.strictObject({ engine: v.string(), start: v.boolean() }), value))
  .handler(async ({ data }): Promise<GateModel | null> => {
    const engine = engineRegistry(await (await import('~/server/catalog/store')).readCatalog()).imageEngine(data.engine)
    if (!engine.vae) return null
    const { modelsGate } = await import('~/server/models-gate/gate')
    return (await modelsGate().stage(engine.vae.standardStage, data.start))[0] ?? null
  })

/** One alternative text-encoder file an engine's role offers to download (a stage of the models manifest) and where it stands. */
export type TextEncoderOffer = { stage: string; title: string; file: string; state: GateModel['state']; progress: GateModel['progress'] }

/**
 * The alternative text encoders an engine offers (its text-encoder role's `offers`): the models gate's state of each stage,
 * `start` (a stage) having weightroom download it. Adult ones are left out unless the open workspace allows adult content.
 */
export const textEncoderOffers = createServerFn({ method: 'POST' })
  .validator((value: { engine: string; start?: string }) => v.parse(v.strictObject({ engine: v.string(), start: v.optional(v.string()) }), value))
  .handler(async ({ data }): Promise<TextEncoderOffer[]> => {
    const [{ readCatalog }, { modelPolicy }, { modelsGate }] = await Promise.all([import('~/server/catalog/store'), import('~/server/models-policy/policy'), import('~/server/models-gate/gate')])
    const offers = engineRegistry(await readCatalog()).imageEngine(data.engine).textEncoder?.offers ?? []
    const policy = await modelPolicy()
    const out: TextEncoderOffer[] = []
    for (const offer of offers) {
      if (offer.adult && !policy.nsfwAllowed) continue
      const model = (await modelsGate().stage(offer.stage, data.start === offer.stage))[0]
      if (model) out.push({ stage: offer.stage, title: model.title, file: model.key.split('/').pop() ?? model.key, state: model.state, progress: model.progress })
    }
    return out
  })

/**
 * An engine's ControlNet files in weightroom (the models gate's `control` stages: its control model and the shared
 * preprocessors): their state and download progress; `start` has weightroom download what is missing. Null for engines
 * without control.
 */
export const controlModelsStatus = createServerFn({ method: 'POST' })
  .validator((value: { engine: string; start: boolean }) => v.parse(v.strictObject({ engine: v.string(), start: v.boolean() }), value))
  .handler(async ({ data }): Promise<GateModel[] | null> => {
    const engine = engineRegistry(await (await import('~/server/catalog/store')).readCatalog()).imageEngine(data.engine)
    if (!engine.control) return null
    const { modelsGate } = await import('~/server/models-gate/gate')
    return await modelsGate().controlStages(engine.control.stage, data.start)
  })

/**
 * Weightroom's recommended sizes for one installed model, for the `/config` size picker, as `engine` runs them by default
 * (`engineSizes`: at most its `performance.megapixels`); null when Weightroom has nothing for it.
 */
export const getModelSizes = createServerFn({ method: 'POST' })
  .validator((value: { modelId?: string; engine?: string }) => v.parse(v.strictObject({ modelId: v.optional(v.string()), engine: v.optional(v.string()) }), value))
  .handler(async ({ data }): Promise<ModelSizes | null> => {
    const [{ weightroom }, { readPolicies }, { modelSizesFor }, { readCatalog }] = await Promise.all([
      import('~/server/weightroom/client'), import('~/server/policies/store'), import('~/server/image-inference/model-docs'), import('~/server/catalog/store'),
    ])
    const engine = data.engine ? engineRegistry(await readCatalog()).image.find((item) => item.id === data.engine) : undefined
    // a model with no sizes of its own (none on its page, Weightroom not answering) takes its engine family's
    const own = data.modelId ? await modelSizesFor(weightroom(), data.modelId, (await readPolicies()).models).catch(() => null) : null
    const sizes = own ?? (engine ? (await import('~/server/image-inference/catalog')).standardSizes(engine) : null)
    return data.engine ? engineSizes(sizes, engine) : sizes
  })

/** The sampling recipe and profile Weightroom holds for a model and for each LoRA, for the `/config` recipe preview. */
export type RecipeInfo = { model: { sampling: ModelSampling | null; profile: ModelProfile | null } | null; loras: { id: string; title: string | null; sampling: ModelSampling | null; profile: ModelProfile | null }[] }

export const getRecipeInfo = createServerFn({ method: 'POST' })
  .validator((value: { modelId: string; loraIds: string[] }) => v.parse(v.strictObject({ modelId: v.string(), loraIds: v.array(v.string()) }), value))
  .handler(async ({ data }): Promise<RecipeInfo> => {
    const [{ weightroom }, { readPolicies }, { modelDocsFor }] = await Promise.all([
      import('~/server/weightroom/client'), import('~/server/policies/store'), import('~/server/image-inference/model-docs'),
    ])
    const policies = (await readPolicies()).models
    const one = async (id: string) => {
      const found = await modelDocsFor(weightroom(), id, policies)
      return found ? { sampling: found.sampling ?? null, profile: found.profile ?? null } : null
    }
    return { model: await one(data.modelId), loras: (await Promise.all(data.loraIds.map(async (id) => ({ id, title: null, ...(await one(id) ?? { sampling: null, profile: null }) })))) }
  })

export const recipeInfoQuery = (modelId: string | undefined, loraIds: string[]) => queryOptions({
  queryKey: ['image-inference', 'recipe', modelId ?? 'none', loraIds],
  queryFn: () => getRecipeInfo({ data: { modelId: modelId!, loraIds } }),
  enabled: Boolean(modelId),
  meta: { reads: [resources.weightroomModels] },
})

export const modelSizesQuery = (modelId: string | undefined, engine?: string) => queryOptions({
  queryKey: ['image-inference', 'model-sizes', modelId ?? 'none', engine ?? 'any'],
  // a model Weightroom does not know (a merge, a file of the user's) takes its engine's sizes
  queryFn: () => getModelSizes({ data: { ...(modelId ? { modelId } : {}), ...(engine ? { engine } : {}) } }),
  enabled: Boolean(modelId || engine),
  meta: { reads: [resources.weightroomModels] },
})

export const imageInferenceQuery = (profileId: string, storeId?: string) => queryOptions({
  queryKey: ['image-inference', profileId, storeId ?? 'locked'],
  queryFn: () => getImageInference({ data: { profileId, storeId: storeId! } }),
  enabled: Boolean(storeId),
  // The configured engines, the catalog that declares them, their documents and the models the workspace allows.
  meta: { reads: [...resources.effectiveSettings('workspace/settings'), resources.settings('global', 'app/catalog'), ...resources.effectiveSettings('agents/'), resources.library, resources.weightroomModels] },
})

export const imageModelCatalogQuery = (engine: string, policies: AppPolicies) => queryOptions({
  queryKey: ['model-library', 'image-models', engine],
  queryFn: () => getImageModelCatalog({ data: { engine } }),
  staleTime: policies.requests.providerRefreshMs,
  meta: { reads: [...resources.effectiveSettings('workspace/settings'), resources.settings('global', 'app/catalog'), resources.library, resources.weightroomModels] },
})
