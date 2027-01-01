import { useQueries, useQuery } from '@tanstack/react-query'
import { imagePromptingQuery } from '~/lib/agent-docs/api'
import { imageModelCatalogQuery } from '~/lib/image-inference/api'
import { type ImageInferenceConfig, inferenceEngines, resolveImageInference } from '~/lib/image-inference/config'
import { lineDefaultModel, lineModels } from '~/lib/image-inference/lines'
import { usePolicies } from '~/lib/policies/context'
import { workspaceSessionQuery } from '~/lib/workspaces/api'

/** The open workspace's store id, or undefined while none is open. */
function useStoreId(): string | undefined {
  const session = useQuery(workspaceSessionQuery)
  return session.data?.active?.storeId
}

/**
 * A config resolved the way runs resolve it, against the prompting and installed models in effect. On a config pinned to an
 * engine line (`pinned`), an empty model runs the line's default model; `noLineModel` says the line has none installed
 * and the engine needs one (its runs are refused, src/plugins/image-edit/make/server/session-setup.ts). `prompting` is
 * its query (loading and error states); `active` is null until the config and the prompting are loaded.
 */
export function useResolvedImageInference(config: ImageInferenceConfig | undefined, pinned?: { engine: string; preset: string }) {
  const policies = usePolicies()
  const storeId = useStoreId()
  const prompting = useQuery(imagePromptingQuery(storeId))
  const engines = config ? inferenceEngines(config) : []
  const catalogs = useQueries({ queries: engines.map((engine) => imageModelCatalogQuery(engine, policies)) })
  const catalogOf = (engine: string) => catalogs[engines.indexOf(engine)]?.data ?? null
  const pinnedModel = config && pinned && !config.model && prompting.data ? lineDefaultModel(prompting.data, pinned, catalogOf(config.engine)) : null
  const resolved = config && pinnedModel ? { ...config, model: pinnedModel } : config
  const active = resolved && prompting.data ? resolveImageInference(resolved, catalogOf, prompting.data, policies.validation.loraStrength) : null
  const catalog = config ? catalogOf(config.engine) : null
  const noLineModel = Boolean(config && pinned && !config.model && prompting.data && catalog && active?.definition.model.required && !lineModels(prompting.data, pinned, catalog).length)
  return { prompting, active, noLineModel }
}
