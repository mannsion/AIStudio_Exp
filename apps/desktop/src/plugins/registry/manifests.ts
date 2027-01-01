import type { PluginManifest } from '~/lib/plugins/contracts'
import { validatePluginManifests } from '~/lib/plugins/registry'
import { imageEditManifest } from '../image-edit/contracts/manifest'
import { modelStudioManifest } from '../model-studio/contracts/manifest'
import { modelLibraryManifest } from '../model-library/contracts/manifest'
import { videoManifest } from '../video/contracts/manifest'
import { charactersManifest } from '../characters/contracts/manifest'
import { soundManifest } from '../sound/contracts/manifest'

/** Pure metadata only: safe to import in validation, middleware and the client. */
export const pluginManifests: readonly PluginManifest[] = [imageEditManifest, modelStudioManifest, modelLibraryManifest, videoManifest, charactersManifest, soundManifest]
validatePluginManifests(pluginManifests)
export function getPluginManifest(id: string): PluginManifest | undefined { return pluginManifests.find((plugin) => plugin.id === id) }
export function pluginForAgent(id: string, subject?: string): PluginManifest | undefined {
  return pluginManifests.find((plugin) => plugin.agents.some((agent) => agent.id === id && (subject === undefined || agent.subject === subject)))
}
export function pluginForPath(path: string): PluginManifest | undefined {
  return pluginManifests.find((plugin) => path === plugin.basePath || path.startsWith(`${plugin.basePath}/`))
}
export function capabilityProvider(id: string, version = 1): PluginManifest | undefined {
  return pluginManifests.find((plugin) => plugin.capabilities.provides.some((capability) => capability.id === id && capability.version === version))
}
