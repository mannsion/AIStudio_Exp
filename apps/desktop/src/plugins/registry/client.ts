import type { PluginClientModule } from '~/lib/plugins/host/contracts'
import { imageEditPlugin } from '../image-edit/client/module'
import { modelStudioPlugin } from '../model-studio/client/module'
import { modelLibraryPlugin } from '../model-library/client/module'
import { videoPlugin } from '../video/client/module'
import { charactersPlugin } from '../characters/client/module'
import { soundPlugin } from '../sound/client/module'
import { movedRoute, validatePluginClientRoutes } from '~/lib/plugins/routes'
import { pluginManifests } from './manifests'

export const pluginModules: readonly PluginClientModule[] = [imageEditPlugin, modelStudioPlugin, modelLibraryPlugin, videoPlugin, charactersPlugin, soundPlugin]
validatePluginClientRoutes(pluginManifests, pluginModules)
export function getPluginModule(id: string): PluginClientModule | undefined { return pluginModules.find((plugin) => plugin.id === id) }

const installedRoutes = pluginModules.flatMap((plugin) => (plugin.routes ?? []).map((route) => route.path))
/** Where an old route of an installed plugin moved (its manifest's `legacyRoutes`), or null when it is a route today or none matches. */
export const movedPluginRoute = (href: string) => movedRoute(pluginManifests, installedRoutes, href)
