import type { AppCatalog } from '../catalog/schema'
import { pluginManifests } from '~/plugins/registry/manifests'
import { createEngineRegistry, type EngineRegistry } from './registry'

export * from './types'
export { checkEngineDeclaration, engineDeclarationSchema, engineModelRoleSchema } from './schema'
export { activeVisionEngine, createEngineRegistry, roleFits, type EngineDeclaration, type EngineModelRule, type EngineRegistry } from './registry'

const cache = new WeakMap<AppCatalog, EngineRegistry>()

/**
 * The app's engine registry: app/catalog's `engines` plus the engines of the plugins enabled when the catalog was read
 * (`catalog.enabledPlugins`). One registry per catalog object, so every caller with the same catalog sees the same
 * engines in the same order.
 */
export function engineRegistry(catalog: AppCatalog): EngineRegistry {
  let registry = cache.get(catalog)
  if (!registry) {
    const enabled = new Set(catalog.enabledPlugins ?? [])
    registry = createEngineRegistry({
      core: catalog.engines,
      plugins: pluginManifests.filter((plugin) => enabled.has(plugin.id) && plugin.engines?.length).map((plugin) => ({ plugin: plugin.id, engines: plugin.engines! })),
    })
    cache.set(catalog, registry)
  }
  return registry
}
