import { pluginManifests } from '~/plugins/registry/manifests'
import { imageEditServer } from '~/plugins/image-edit/server/module'
import { modelStudioServerModule } from '~/plugins/model-studio/server/module'
import { videoServer } from '~/plugins/video/server/module'
import { charactersServer } from '~/plugins/characters/server/module'
import { soundServer } from '~/plugins/sound/server/module'
import type { AppPolicies } from '~/lib/policies/schema'

/**
 * Executable registrations remain separate from mutable catalog data and from client modules. A plugin's
 * server half supplies subject adapters, profile values and workspace toolsets (the tool provider runs them
 * for Conductor's agent turns); its manifest's `conductor` half names the agents Conductor runs and the
 * AI-only toolsets they use there.
 */
export const pluginServerModules = [imageEditServer, modelStudioServerModule, videoServer, charactersServer, soundServer]
const seenTools = new Set<string>()
for (const module of pluginServerModules) {
  const manifest = pluginManifests.find((plugin) => plugin.id === module.id)
  if (!manifest || Object.keys(module.profiles).length !== manifest.agents.length || manifest.agents.some((agent) => !Object.hasOwn(module.profiles, agent.id))) throw new Error(`Plugin ${module.id} must implement exactly its declared agent adapters.`)
  for (const toolset of module.toolsets) {
    if (seenTools.has(toolset.id)) throw new Error(`Duplicate plugin toolset adapter: ${toolset.id}.`)
    if (!toolset.register) throw new Error(`Plugin toolset ${toolset.id} must declare workspace tools; AI-only toolsets belong to its Conductor half.`)
    seenTools.add(toolset.id)
  }
  // Every agent turn runs in Conductor: a plugin with agents declares its Conductor half for each of them.
  if (manifest.agents.some((agent) => !manifest.conductor?.agents.includes(agent.id))) throw new Error(`Plugin ${module.id} must declare its agents in its Conductor half.`)
}
export const pluginProfileAdapters = pluginServerModules.flatMap((module) => pluginManifests.find((plugin) => plugin.id === module.id)!.agents.map((agent) => ({ owner: module.id, ...agent, adapter: module.profiles[agent.id] })))
export const pluginToolsets = pluginServerModules.flatMap((module) => module.toolsets)
export const loadPluginBackends = (policies?: AppPolicies) => Promise.all(pluginServerModules.map((module) => module.createBackend(policies)))
