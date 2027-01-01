import type { AgentModelCheck, AgentModelFixes, AgentModelScope, ProviderVisionQuestion, StaleAgentModel, UnreachableProvider } from '~/lib/agents/model-check'
import { effectiveAgentModel, type AppSettings } from '~/lib/app-settings'
import type { AppCatalog } from '~/lib/catalog/schema'
import { findListedModel, imageInputOf, type OpenAIChatModel } from '~/lib/openai-chat'
import type { PluginSetupStatus } from '~/lib/plugins/contracts'
import { effectiveProvider, effectiveProviderSettings } from '~/lib/providers'
import { aiProxy } from '~/server/ai-proxy/client'
import { readCatalog } from '~/server/catalog/store'
import { pluginSetup } from '~/server/plugins/setup'
import { catalogImageInput, providerModels } from '~/server/providers/models'
import { settingsEngine } from '~/server/settings-engine/service'
import { readSettings } from '~/server/settings-store'

/** How long one provider's model listing may take before the check counts it unreachable. */
const LISTING_MS = 8000

/** Where the check reads plugin readiness, settings and the catalog and lists a provider's models; the app's own by default. */
export type ModelCheckDeps = {
  statuses(): Promise<PluginSetupStatus[]>
  settings(): Promise<AppSettings>
  catalog(): Promise<AppCatalog>
  models(provider: string): Promise<OpenAIChatModel[]>
}

type Checked = { scope: AgentModelScope; id: string; name: string; provider: string; model: string }

/** Finds the enabled plugins' agents whose saved model their provider no longer lists, and the providers whose pictures
 * setting is Automatic while neither the listing nor the provider catalog says whether the agents' models take pictures.
 * What plugin setup already reports (no provider, no model, a provider off or unknown) is skipped. */
export async function checkAgentModels(deps: ModelCheckDeps): Promise<AgentModelCheck> {
  const [statuses, settings, catalog] = await Promise.all([deps.statuses(), deps.settings(), deps.catalog()])
  const agents = new Map<string, Checked>()
  const add = (scope: AgentModelScope, id: string) => {
    const key = `${scope}:${id}`
    if (agents.has(key)) return
    const saved = effectiveAgentModel(scope === 'agent' ? settings.agents[id] : settings.proxyAgents[id], settings)
    const profiles = scope === 'agent' ? catalog.agentProfiles : catalog.proxyAgents
    if (!saved.provider || !saved.model) return
    const definition = effectiveProvider(saved.provider, catalog, settings)
    if (!definition || !effectiveProviderSettings(saved.provider, settings)?.enabled) return
    agents.set(key, { scope, id, name: profiles.find((profile) => profile.id === id)?.name ?? id, provider: saved.provider, model: saved.model })
  }
  for (const status of statuses) {
    if (!status.enabled) continue
    for (const id of status.requiredAgents) add('agent', id)
    for (const id of status.requiredProxyAgents) add('proxy', id)
  }
  const byProvider = new Map<string, Checked[]>()
  for (const agent of agents.values()) byProvider.set(agent.provider, [...byProvider.get(agent.provider) ?? [], agent])
  const label = (provider: string) => effectiveProvider(provider, catalog, settings)?.label ?? provider
  const listings = await Promise.all([...byProvider.keys()].map(async (provider): Promise<{ provider: string; items: OpenAIChatModel[] } | { provider: string; error: string }> => {
    // a provider that does not answer in time (a busy local server, one serving long agent turns) counts as unreachable: the app's
    // boot waits on this check, and one slow listing must not hold every page on "Starting AIStudio"
    let timer: ReturnType<typeof setTimeout> | undefined
    const late = new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error(`${label(provider)} did not list its models within ${LISTING_MS / 1000} s.`)), LISTING_MS) })
    try { return { provider, items: await Promise.race([deps.models(provider), late]) } } catch (error) { return { provider, error: error instanceof Error ? error.message : String(error) } } finally { clearTimeout(timer) }
  }))
  const stale: StaleAgentModel[] = []
  const vision: ProviderVisionQuestion[] = []
  const unreachable: UnreachableProvider[] = []
  for (const listing of listings) {
    const { provider } = listing
    if ('error' in listing) { unreachable.push({ provider, providerLabel: label(provider), error: listing.error }); continue }
    const items = listing.items
    if (!items.length) continue
    const ids = items.map((item) => item.id)
    const fine: string[] = []
    for (const agent of byProvider.get(provider)!) {
      if (findListedModel(items, agent.model)) { if (!fine.includes(agent.model)) fine.push(agent.model); continue }
      stale.push({ scope: agent.scope, id: agent.id, name: agent.name, provider, providerLabel: label(provider), model: agent.model, models: ids })
    }
    const images = effectiveProviderSettings(provider, settings)?.images
    if (images && images !== 'auto') continue
    const definition = effectiveProvider(provider, catalog, settings)
    const unknown: string[] = []
    // a stale agent picks from the listing on the same screen, so its models are asked about now, not after the save
    const asked = stale.some((entry) => entry.provider === provider) ? [...new Set([...fine, ...ids])] : fine
    for (const model of asked) {
      const item = findListedModel(items, model)!
      if ((imageInputOf(item) ?? await catalogImageInput(definition?.modelCatalog, model)) === undefined) unknown.push(model)
    }
    if (unknown.length) vision.push({ provider, providerLabel: label(provider), models: unknown })
  }
  const order = (a: { providerLabel: string }, b: { providerLabel: string }) => a.providerLabel.localeCompare(b.providerLabel)
  stale.sort((a, b) => order(a, b) || a.name.localeCompare(b.name))
  vision.sort(order)
  unreachable.sort(order)
  return { stale, vision, unreachable }
}

/** The check against the app's own settings, catalog and providers. */
export async function agentModelCheck(): Promise<AgentModelCheck> {
  return checkAgentModels({
    statuses: () => pluginSetup.list(),
    settings: readSettings,
    catalog: readCatalog,
    models: (provider) => providerModels(provider, { settings: readSettings, catalog: readCatalog, proxy: aiProxy }),
  })
}

/** A raw patch of the `app/settings` value: only the answered fields change, so nothing the user removed comes back. */
export function patchAgentModels(value: unknown, fixes: AgentModelFixes): Record<string, unknown> {
  const next = structuredClone(value) as Record<string, any>
  for (const fix of fixes.agents) {
    const group = scopeGroup(fix.scope)
    const entry = next?.[group]?.[fix.id]
    if (!entry || typeof entry !== 'object') throw new Error(`The ${fix.scope === 'agent' ? 'agent' : 'proxy agent'} "${fix.id}" is not in the app settings.`)
    if (!entry.provider && next?.defaultModel?.provider) entry.provider = next.defaultModel.provider
    entry.model = fix.model
  }
  for (const fix of fixes.images) {
    const entry = next?.providers?.[fix.provider] ?? (Array.isArray(next?.customProviders) ? next.customProviders.find((item: { id?: unknown }) => item?.id === fix.provider) : undefined)
    if (!entry || typeof entry !== 'object') throw new Error(`The provider "${fix.provider}" is not in the app settings.`)
    entry.images = fix.value
  }
  return next
}

const scopeGroup = (scope: AgentModelScope) => scope === 'agent' ? 'agents' : 'proxyAgents'

/** Saves the user's answers into `app/settings`, then checks again. */
export async function applyAgentModelFixes(fixes: AgentModelFixes): Promise<AgentModelCheck> {
  await settingsEngine.update('global', 'app/settings', (value) => patchAgentModels(value, fixes))
  return agentModelCheck()
}
