import type { SettingsDocument } from '~/lib/settings-engine/types'
import { effectiveAgentModel, parseAppSettings } from '~/lib/app-settings'
import { activeToolsets } from '~/lib/agents/catalog'
import { catalogFromDocuments } from '~/lib/catalog/schema'
import { policiesFromDocuments } from '~/lib/policies/schema'
import { parsePluginSettings } from '~/lib/plugins/config'
import type { PluginManifest, PluginSetupIssue, PluginSetupStatus } from '~/lib/plugins/contracts'
import { parseServiceSettings } from '~/lib/services/config'
import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import { pluginSetupHref } from '~/lib/plugins/routes'
import { pluginManifests } from '~/plugins/registry/manifests'
import { effectiveProvider, effectiveProviderSettings } from '~/lib/providers'
import { providerAuthorizationEvidence } from '../providers/authorization-evidence'

export type PluginSetupCapture = {
  documents: SettingsDocument[]
  credentials: Record<string, string>
}

/**
 * What a plugin still needs, from a coherent global capture. An enabled plugin is configured as soon as nothing it needs
 * is missing: each of its agents has a provider and model, the provider is on with its sign-in or key, its runtime
 * services are set up with their devices, and the plugins whose capabilities it uses are configured. There is nothing to
 * confirm: turning a plugin on is the permission, so new tools, another model or a renewed key never ask again. Each
 * issue says what is missing and what fixes it. Workspace identity and content never affect it.
 */
export async function evaluatePluginSetup(manifest: PluginManifest, capture: PluginSetupCapture, manifests: readonly PluginManifest[] = pluginManifests): Promise<PluginSetupStatus> {
  const catalog = catalogFromDocuments(capture.documents)
  const policies = policiesFromDocuments(capture.documents)
  const settings = parseAppSettings(capture.documents.find((document) => document.id === 'app/settings')?.value, catalog, policies)
  const plugins = parsePluginSettings(capture.documents.find((document) => document.id === 'app/plugins')?.value)
  const { connections } = parseServiceSettings(capture.documents.find((document) => document.id === 'app/services')?.value)
  const isRequired = manifest.required === true
  const enabled = isRequired || plugins.entries[manifest.id]?.enabled === true
  const issues: PluginSetupIssue[] = []
  const services = new Set(manifest.requirements.services)
  // an optional service set up as local is prepared and checked like a required one; off, it is simply not used
  for (const id of manifest.requirements.optionalServices ?? []) if (connections[id]?.mode === 'local') services.add(id)
  const modelGroups = new Set(manifest.requirements.modelGroups)
  const tools = new Set<string>()
  const requiredProxyAgents: string[] = []
  const here = pluginSetupHref(manifest.id)
  const issue = (id: string, label: string, message: string, action: string, href = here) => issues.push({ id, label, message, action, href })
  if (!enabled) issue('disabled', manifest.label, 'It is turned off.', 'Turn it on')

  function model(id: string, label: string, choice: { provider: string; model: string; toolsets: Record<string, boolean> } | undefined) {
    if (!choice?.provider || !choice.model.trim()) { issue(id, label, 'No provider and model is chosen for this agent.', 'Choose its model'); return }
    const definition = effectiveProvider(choice.provider, catalog, settings)
    if (!definition) { issue(id, label, `Its provider (${choice.provider}) is not available any more.`, 'Choose its model'); return }
    const provider = effectiveProviderSettings(choice.provider, settings)
    if (!provider?.enabled) { issue(`provider:${choice.provider}`, label, `Its provider, ${definition.label}, is turned off.`, 'Turn the provider on', '/settings/providers'); return }
    if (!provider.baseUrl.trim() && !definition.defaultBaseUrl.trim()) { issue(`address:${choice.provider}`, definition.label, 'No base URL is set.', 'Set the address', '/settings/providers'); return }
    const secret = provider.auth === 'sign-in' ? `providers.${definition.id}.oauth` : definition.secretId
    const authorized = providerAuthorizationEvidence(capture.credentials[secret], provider.auth === 'sign-in').valid || (definition.apiKey === 'optional' && provider.auth !== 'sign-in')
    if (!authorized) {
      const signIn = provider.auth === 'sign-in'
      issue(`credential:${definition.id}`, definition.label, signIn ? 'Not signed in.' : 'No API key is saved.', signIn ? 'Sign in' : 'Add the API key', '/settings/providers')
    }
  }

  for (const required of manifest.agents) {
    const profile = catalog.agentProfiles.find((profile) => profile.id === required.id)
    if (!profile || profile.subject !== required.subject) { issue(required.id, required.id, 'The app catalog does not declare this agent.', 'Open global settings', '/settings/global'); continue }
    const saved = settings.agents[profile.id]
    const effective = effectiveAgentModel(saved, settings)
    model(profile.id, profile.name, { provider: effective.provider, model: effective.model, toolsets: saved?.toolsets ?? {} })
    for (const id of activeToolsets(profile, saved?.toolsets)) {
      tools.add(id)
      for (const service of catalog.toolsets.find((toolset) => toolset.id === id)?.runtimeServices ?? []) services.add(service)
    }
  }
  for (const requirement of manifest.requirements.proxyAgents) {
    if (!requirement.whenToolsets.some((id) => tools.has(id))) continue
    const profile = catalog.proxyAgents.find((profile) => profile.id === requirement.id)
    if (!profile) { issue(requirement.id, requirement.id, 'The app catalog does not declare this service agent.', 'Open global settings', '/settings/global'); continue }
    requiredProxyAgents.push(profile.id)
    const saved = settings.proxyAgents[profile.id]
    const effective = effectiveAgentModel(saved, settings)
    model(`proxy:${profile.id}`, profile.name, { provider: effective.provider, model: effective.model, toolsets: saved?.toolsets ?? {} })
    for (const id of activeToolsets(profile, saved?.toolsets)) {
      for (const service of catalog.proxyToolsets.find((toolset) => toolset.id === id)?.runtimeServices ?? []) services.add(service)
    }
  }
  for (const id of services) {
    const connection = connections[id]
    const definition = bootstrap.services.find((service) => service.id === id)
    const label = definition?.label ?? id
    if (!connection || connection.mode === 'disabled') issue(`service:${id}`, label, 'This service is not set up.', 'Open runtime setup', '/settings/setup')
    if (definition?.hardware && connection?.mode === 'local' && !connection.device) issue(`device:${id}`, label, 'No compute device is chosen for it.', 'Choose a device', '/settings/setup')
  }
  for (const capability of manifest.capabilities.requires) {
    if (capability.optional || (capability.whenToolsets && !capability.whenToolsets.some((id) => tools.has(id)))) continue
    const provider = manifests.find((plugin) => plugin.capabilities.provides.some((provided) => provided.id === capability.id && provided.version === capability.version))
    if (!provider) { issue(`capability:${capability.id}`, capability.id, 'No installed plugin provides it.', 'See plugins'); continue }
    if (provider.id === manifest.id) continue
    const dependency = await evaluatePluginSetup(provider, capture, manifests)
    if (!dependency.configured) issue(`capability:${capability.id}`, provider.label, `${manifest.label} uses it, and it needs setup first.`, `Set up ${provider.label}`, pluginSetupHref(provider.id))
    for (const service of dependency.requiredServices) services.add(service)
    for (const group of dependency.requiredModelGroups) modelGroups.add(group)
  }
  const configured = enabled && issues.length === 0
  return { id: manifest.id, label: manifest.label, enabled, required: isRequired, configured, ready: configured, issues, requiredAgents: manifest.agents.map((agent) => agent.id), requiredProxyAgents, requiredServices: [...services].sort(), requiredModelGroups: [...modelGroups].sort() }
}
