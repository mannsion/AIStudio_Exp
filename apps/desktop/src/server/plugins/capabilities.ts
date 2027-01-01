import type { CapabilityToken } from '~/lib/plugins/host/capabilities'
import { pluginManifests } from '~/plugins/registry/manifests'
import { createPluginBackends } from './backend'

/** Non-agent feature operations use the same declared capability and setup checks. */
export async function requireServerCapability<T>(consumer: string, token: CapabilityToken<T>): Promise<T> {
  const { loadPluginBackends } = await import('./registry')
  const bindings = createPluginBackends(pluginManifests, await loadPluginBackends())
  return bindings.scope(consumer).require(token)
}
