import { AGENT_SPEEDS } from '../agents/tuning'
import * as v from 'valibot'
import type { DecisionProviderDefinition, ProviderDefinition, SoundProviderDefinition } from '../providers/types'
import type { EngineDeclaration } from '../engines/registry'
import { engineDeclarationSchema } from '../engines/schema'
import type { AgentProfileInfo, ProxyAgentInfo, ToolsetInfo } from '../agents/catalog'
import type { SettingsDocument } from '../settings-engine/types'
import { pluginCatalogSchemaEntries, type PluginCatalogValues } from '~/plugins/registry/settings'
import { pluginManifests } from '~/plugins/registry/manifests'
import { agentDocSpec } from '../agent-docs/catalog'

export type AppCatalog = PluginCatalogValues & {
  providers: ProviderDefinition[]
  /** Models that answer typed questions (judges); absent in a document written before they existed. */
  decisionProviders: DecisionProviderDefinition[]
  /** Voice, sound-effect and music providers; absent in a document written before they existed. */
  soundProviders: SoundProviderDefinition[]
  engines: EngineDeclaration[]
  agentProfiles: AgentProfileInfo[]
  toolsets: ToolsetInfo[]
  proxyAgents: ProxyAgentInfo[]
  proxyToolsets: ToolsetInfo[]
  /**
   * The plugins enabled when this catalog was read (app/plugins, plus required plugins): their manifests' engines join
   * the engine registry (src/lib/engines). Not part of the app/catalog document.
   */
  enabledPlugins: readonly string[]
}

const id = v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/))
const text = v.string()
const count = v.pipe(v.number(), v.integer(), v.minValue(1), v.maxValue(Number.MAX_SAFE_INTEGER))
const api = v.picklist(['openai-completions', 'openai-responses', 'openai-codex-responses', 'anthropic-messages', 'google-generative-ai'])
/** Agent subject kinds are the installed plugins' (each agent in a manifest names the kind it talks about). */
const subject = v.picklist([...new Set(pluginManifests.flatMap((plugin) => plugin.agents.map((agent) => agent.subject)))] as [string, ...string[]])
const optionalTools = v.array(v.strictObject({ id, on: v.boolean() }))
const toolset = v.strictObject({ id, label: text, description: text, subjects: v.union([v.literal('any'), v.array(subject)]), imageEngine: v.optional(v.boolean()), runtimeServices: v.optional(v.array(id)), tools: v.record(text, v.boolean()) })
export const catalogSchema = v.strictObject({
  ...pluginCatalogSchemaEntries,
  providers: v.array(v.strictObject({
    id, label: text, description: text, secretId: text, defaultBaseUrl: text, fallbackModelIds: v.array(text), runtimeApi: api, serviceTiers: v.optional(v.array(v.picklist(AGENT_SPEEDS))), reasoningModelPattern: v.optional(text),
    /** A pi-ai built-in catalog name (`src/server/providers/models.ts`), used as the image-input fallback when a model listing stays silent. */
    modelCatalog: v.optional(text),
    signIn: v.optional(v.strictObject({ flow: v.picklist(['xai', 'openai-codex']), label: text, baseUrl: v.optional(text), runtimeApi: v.optional(api), models: v.optional(v.picklist(['listing', 'catalog'])) })),
    /** Absent: an API key is required. `optional`: the server may run without one (a self-hosted server you run); a saved key is always sent. */
    apiKey: v.optional(v.picklist(['required', 'optional'])),
    concurrency: v.strictObject({ parallel: v.boolean(), maxParallel: count, locked: v.optional(text), mode: v.optional(v.picklist(['provider', 'model'])) }),
  })),
  /**
   * Judges: models that answer typed questions about a state (`DecisionProviderDefinition`). Optional, so a stored catalog
   * written before they existed still reads; consumers take `?? []`.
   */
  decisionProviders: v.optional(v.array(v.strictObject({
    id, label: text, description: text, secretId: text, defaultBaseUrl: text, runtimeApi: v.picklist(['systemone', 'openai-decisions']), fallbackModelIds: v.array(text),
    modalities: v.array(v.picklist(['text', 'image'])),
    primitives: v.array(v.picklist(['choice', 'score', 'noul', 'box'])),
    apiKey: v.optional(v.picklist(['required', 'optional'])),
    customBaseUrl: v.optional(v.boolean()),
    concurrency: v.strictObject({ parallel: v.boolean(), maxParallel: count, locked: v.optional(text) }),
  }))),
  /** Sound providers (`SoundProviderDefinition`). Optional, like judges; consumers take `?? []`. */
  soundProviders: v.optional(v.array(v.strictObject({
    id, label: text, description: text, secretId: text, defaultBaseUrl: text, runtimeApi: v.literal('elevenlabs'), fallbackModelIds: v.array(text),
    capabilities: v.array(v.picklist(['speech', 'dialogue', 'voice-design', 'sound-effects', 'music'])),
    apiKey: v.optional(v.picklist(['required', 'optional'])),
    customBaseUrl: v.optional(v.boolean()),
    concurrency: v.strictObject({ parallel: v.boolean(), maxParallel: count, locked: v.optional(text) }),
  }))),
  engines: v.array(engineDeclarationSchema),
  agentProfiles: v.array(v.strictObject({ id, name: text, subject, required: v.array(id), optional: optionalTools, subjectImageSetup: v.optional(v.boolean()) })),
  toolsets: v.array(toolset), proxyAgents: v.array(v.strictObject({ id, name: text, description: text, optional: optionalTools })), proxyToolsets: v.array(toolset),
})

/** Declarations choose supported adapters; executable implementations are never loaded from config. */
/** Required plugins: always enabled, with or without app/plugins. */
const requiredPlugins = () => pluginManifests.filter((plugin) => plugin.required).map((plugin) => plugin.id)

/** The enabled plugin ids an app/plugins value names (required plugins always), sorted. */
export function enabledPluginIds(pluginsValue: unknown): string[] {
  const entries = (pluginsValue && typeof pluginsValue === 'object' ? (pluginsValue as { entries?: Record<string, { enabled?: unknown }> }).entries : undefined) ?? {}
  return [...new Set([...requiredPlugins(), ...Object.entries(entries).filter(([, entry]) => entry?.enabled === true).map(([id]) => id)])].sort()
}

export function parseCatalog(value: unknown, enabledPlugins: readonly string[] = requiredPlugins()): AppCatalog {
  const parsed = v.parse(catalogSchema, value)
  const catalog = { ...parsed, decisionProviders: parsed.decisionProviders ?? [], soundProviders: parsed.soundProviders ?? [], enabledPlugins: [...enabledPlugins].sort() } as AppCatalog
  for (const [name, entries] of Object.entries({ providers: catalog.providers, decisionProviders: catalog.decisionProviders, soundProviders: catalog.soundProviders, engines: catalog.engines, profiles: catalog.agentProfiles, toolsets: catalog.toolsets, proxyAgents: catalog.proxyAgents, proxyToolsets: catalog.proxyToolsets })) {
    if (new Set(entries.map((entry) => entry.id)).size !== entries.length) throw new Error(`Duplicate ${name} identifier.`)
  }
  for (const judge of catalog.decisionProviders) {
    if (judge.secretId !== `judges.${judge.id}.apiKey`) throw new Error(`Judge ${judge.id} must own its credential identifier.`)
    if (!judge.primitives.length) throw new Error(`Judge ${judge.id} answers no question type.`)
  }
  for (const sound of catalog.soundProviders) {
    if (sound.secretId !== `sound.${sound.id}.apiKey`) throw new Error(`Sound provider ${sound.id} must own its credential identifier.`)
    if (!sound.capabilities.length) throw new Error(`Sound provider ${sound.id} offers no capability.`)
    if (sound.defaultBaseUrl) {
      const parsed = new URL(sound.defaultBaseUrl)
      if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password) throw new Error('Provider endpoints must be HTTP(S) addresses without embedded credentials.')
    }
  }
  for (const provider of catalog.providers) {
    if (provider.reasoningModelPattern) new RegExp(provider.reasoningModelPattern)
    if (provider.secretId !== `providers.${provider.id}.apiKey`) throw new Error(`Provider ${provider.id} must own its credential identifier.`)
    for (const url of [provider.defaultBaseUrl, provider.signIn?.baseUrl]) if (url) {
      const parsed = new URL(url)
      if (!['http:', 'https:'].includes(parsed.protocol) || parsed.username || parsed.password) throw new Error('Provider endpoints must be HTTP(S) addresses without embedded credentials.')
    }
  }
  for (const profile of catalog.agentProfiles) {
    for (const name of [...profile.required, ...profile.optional.map((entry) => entry.id)]) {
      const tool = catalog.toolsets.find((entry) => entry.id === name)
      if (!tool || (tool.subjects !== 'any' && !tool.subjects.includes(profile.subject))) throw new Error(`Agent ${profile.id} has an incompatible toolset: ${name}.`)
    }
    if (!agentDocSpec(`profiles/${profile.id}`, catalog)) throw new Error(`Agent ${profile.id} has no agent document contract (installed plugins declare them).`)
  }
  for (const agent of catalog.proxyAgents) for (const tool of agent.optional) if (!catalog.proxyToolsets.some((entry) => entry.id === tool.id)) throw new Error(`Unknown proxy toolset: ${tool.id}.`)
  for (const tool of catalog.toolsets) {
    const declaration = agentDocSpec(`toolsets/${tool.id}`, catalog)
    if (!declaration) throw new Error(`Toolset ${tool.id} has no agent document contract (installed plugins declare them).`)
    for (const name of Object.keys(tool.tools)) if (!declaration.sections.some((section) => section.name === `Tool: ${name}`)) throw new Error(`Tool ${name} needs a document section.`)
  }
  return catalog
}

export function catalogFromDocuments(documents: readonly SettingsDocument[]): AppCatalog {
  const document = documents.find((item) => item.id === 'app/catalog')
  if (!document) throw new Error('Required settings document is missing: app/catalog.')
  return parseCatalog(document.value, enabledPluginIds(documents.find((item) => item.id === 'app/plugins')?.value))
}
