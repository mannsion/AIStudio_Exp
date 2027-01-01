import { getProfile } from '../../../lib/agents/catalog'
import type { AppCatalog } from '../../../lib/catalog/schema'
import { pluginProfileAdapters } from '~/server/plugins/registry'
import type { AgentProfile } from './types'

/** Code supplies subject values; all agent identity and tool selection comes from the catalog. */
export function getProfileImplementation(id: string, catalog: AppCatalog): AgentProfile | undefined {
  const info = getProfile(id, catalog)
  if (!info) return undefined
  const registration = pluginProfileAdapters.find((entry) => entry.id === id && entry.subject === info.subject)
  return registration ? { ...registration.adapter, info } : undefined
}

export { profileDoc, type AgentProfile } from './types'
