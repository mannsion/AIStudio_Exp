import type { AgentDocs } from '~/lib/agent-docs/docs'
import type { AppSettings } from '~/lib/app-settings'
import type { AppCatalog } from '~/lib/catalog/schema'
import type { AppPolicies } from '~/lib/policies/schema'
import type { AgentAttachment } from '~/lib/agents/types'
import type { AgentImage } from '../../../../../infrastructure/conductor/contracts/agents'
import type { ActiveImageInference, ImageInferenceConfig } from '~/lib/image-inference/config'
import type { ImageModelCatalog } from '~/lib/image-inference/catalog'
import type { WeightroomClient as NativeWeightroomClient } from '../../../../../infrastructure/weightroom/packages/client/mod'
import type { AiProxyClient } from '~/server/ai-proxy/client'
import type { SubjectAdapter } from './subjects'
import { createPluginBackends, type PluginBackend, type PluginBackendScope } from '~/server/plugins/backend'
import { pluginManifests } from '~/plugins/registry/manifests'

export type AgentServiceDependencies = {
  proxy: AiProxyClient
  settings(): Promise<AppSettings>
  catalog(): Promise<AppCatalog>
  policies(): Promise<AppPolicies>
  docs(): Promise<AgentDocs>
  imageInference(profileId: string, docs: AgentDocs): Promise<ActiveImageInference>
  /**
   * Resolve an explicit image config through the same catalogs, docs and workflows as an agent profile's own: a feature
   * that owns its setup (an image session's engine line and its folders) picks the config and resolves it here.
   */
  resolveImageInference?(config: ImageInferenceConfig, docs: Pick<AgentDocs, 'prompting' | 'policies'>): Promise<ActiveImageInference>
  backends(policies?: AppPolicies): Promise<readonly PluginBackend[]>
  /**
   * The open workspace's identity (its store id): backends built with policies capture that workspace's stores, so
   * they are cached per workspace as well as per policies. Absent: one workspace (tests).
   */
  workspace?(): string
  /**
   * Change the open workspace's copy of an agent doc (`change` gets the text in effect and returns the new text): an agent
   * promoting what it learned into the workspace's rules. Shown and revertable in Settings › Workspace settings.
   */
  editDoc?(id: string, change: (text: string) => string): Promise<void>
  /** Change a workspace settings document (`change` gets the value in effect): an agent promoting a rule for one model or LoRA. */
  editSetting?(id: string, change: (value: unknown) => unknown): Promise<void>
  /** What an engine can run here: its installed models, LoRAs and VAEs (src/server/image-inference/catalog.ts). */
  imageCatalog?(engine: string): Promise<ImageModelCatalog>
  /** Read the library again on the next catalog lookup (after a download). */
  refreshImageCatalogs?(): void
  /**
   * Weightroom's full client: search the model store and its local catalog, read and survey model pages, keep research
   * notes, download. `timeoutMs` replaces the usual deadline per request (a survey queues behind Weightroom's request gate).
   */
  modelStore?(options?: { timeoutMs?: number }): Promise<NativeWeightroomClient>
  /** Make an agent profile's image inference this config (the same as /config saving it). */
  saveImageInference?(profileId: string, config: ImageInferenceConfig): Promise<void>
  /** An agent profile's saved image inference config (what /config shows). */
  imageInferenceConfig?(profileId: string): Promise<ImageInferenceConfig>
  /** The open workspace allows adult content (its NSFW setting): searches and pickers show it. */
  allowNsfw?(): Promise<boolean>
}

/** The shared runtime knows adapters and capabilities, never feature stores or jobs. */
export type AgentServices = Omit<AgentServiceDependencies, 'backends'> & {
  plugins: PluginBackendScope
  subjects: Readonly<Record<string, SubjectAdapter>>
  capture(policies: AppPolicies, owner: string): Promise<AgentServices>
  describeAttachment(item: AgentAttachment, policies: AppPolicies): Promise<string>
  /** The attachment's own picture, when its plugin offers one and it still reads; null otherwise. */
  attachmentImage(item: AgentAttachment, policies: AppPolicies): Promise<AgentImage | null>
}

// `resolve()` builds plugin backends twice per call (once with no policies, then again through `capture` with the real
// ones) and again on every later call for the same session. Built with policies they capture the stores of the
// workspace open at that moment (a plugin's `capture` binds its file store), so the cache is keyed by the workspace and
// the exact policies content: another workspace, or a real settings change, rebuilds; the same workspace with the same
// content reuses. One cache per `deps.backends` function (a stable module singleton in production; each test fixture's
// own closure in tests, so cached builds never leak across them); nothing here is invalidated by an arbitrary timer.
const backendsCache = new WeakMap<AgentServiceDependencies['backends'], Map<string, Promise<readonly PluginBackend[]>>>()
const NO_POLICIES_KEY = '\u0000none'

function backendsFor(deps: AgentServiceDependencies, policies?: AppPolicies): Promise<readonly PluginBackend[]> {
  let perDeps = backendsCache.get(deps.backends)
  if (!perDeps) { perDeps = new Map(); backendsCache.set(deps.backends, perDeps) }
  const key = policies ? `${deps.workspace?.() ?? ''}\n${JSON.stringify(policies)}` : NO_POLICIES_KEY
  const cached = perDeps.get(key)
  if (cached) return cached
  const built = deps.backends(policies)
  built.catch(() => perDeps!.delete(key))
  perDeps.set(key, built)
  if (perDeps.size > 8) perDeps.clear()
  return built
}

export async function createAgentServices(deps: AgentServiceDependencies, policies?: AppPolicies, owner: string | null = null): Promise<AgentServices> {
  const bindings = createPluginBackends(pluginManifests, await backendsFor(deps, policies))
  return {
    ...deps, subjects: bindings.subjects, plugins: bindings.scope(owner),
    capture: (current, pluginId) => createAgentServices(deps, current, pluginId),
    describeAttachment: (item, current) => bindings.describeAttachment(owner, item, current),
    attachmentImage: (item, current) => bindings.attachmentImage(owner, item, current),
  }
}

export async function appServices(): Promise<AgentServices> {
  const [{ loadPluginBackends }, { aiProxy }, { readSettings }, { activeImageInference, resolveActiveImageInference }, { agentDocStore }, { readCatalog }, { readPolicies }, { settingsEngine }, { imageModelCatalog, refreshImageModelCatalogs }, { runtimeWeightroom }, { imageInferenceStore }, { modelPolicy }] = await Promise.all([
    import('../plugins/registry'), import('../ai-proxy/client'), import('../settings-store'),
    import('../image-inference/active'), import('../agent-docs/store'), import('../catalog/store'), import('../policies/store'),
    import('../settings-engine/service'), import('../image-inference/catalog'), import('../weightroom/client'), import('../image-inference/config-store'), import('../models-policy/policy'),
  ])
  const { activeWorkspace } = await import('../workspaces/session')
  return createAgentServices({ proxy: aiProxy, settings: readSettings, catalog: readCatalog, policies: readPolicies, docs: () => agentDocStore.load(), imageInference: activeImageInference,
    resolveImageInference: (config, docs) => resolveActiveImageInference(config, docs), backends: loadPluginBackends,
    workspace: () => activeWorkspace()?.storeId ?? '',
    editDoc: async (id, change) => {
      const detail = await agentDocStore.detail(id)
      await agentDocStore.save(id, change(detail.overrideText ?? detail.defaultText))
    },
    editSetting: async (id, change) => { await settingsEngine.update('workspace', id, (value) => change(value)) },
    imageCatalog: (engine) => imageModelCatalog(engine),
    refreshImageCatalogs: refreshImageModelCatalogs,
    modelStore: runtimeWeightroom,
    saveImageInference: async (profileId, config) => { await imageInferenceStore.set(profileId, config) },
    imageInferenceConfig: (profileId) => imageInferenceStore.get(profileId),
    allowNsfw: async () => (await modelPolicy()).nsfwAllowed,
  })
}
