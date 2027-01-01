import type { AgentAttachment } from '~/lib/agents/types'
import type { AppPolicies } from '~/lib/policies/schema'
import type { AgentImage } from '../../../../../infrastructure/conductor/contracts/agents'
import type { CapabilityToken } from '~/lib/plugins/host/capabilities'
import { PluginCapabilityUnavailableError } from '~/lib/plugins/host/capabilities'
import type { SubjectAdapter } from '~/server/agents/subjects'
import type { PluginManifest } from '~/lib/plugins/contracts'
import type { AgentProfileAdapter } from '~/server/agents/profiles/types'
import type { Toolset } from '~/server/agents/toolsets/types'
import type { DiskUseProvider } from '~/server/disk-use/provider'

export type PluginServerCapability = { id: string; version: number; value: unknown }
export const serverCapability = <T>(token: CapabilityToken<T>, value: T): PluginServerCapability => ({ id: token.id, version: token.version, value })
export type PluginBackend = {
  id: string
  context: unknown
  subjects: readonly SubjectAdapter[]
  capabilities: readonly PluginServerCapability[]
  attachments: Readonly<Record<string, {
    capability: { id: string; version: number }
    describe(item: AgentAttachment, policies: AppPolicies): Promise<string>
    /** The attachment's own picture, when it has one; null when it cannot be read (deleted, damaged, etc). */
    image?(item: AgentAttachment, policies: AppPolicies): Promise<AgentImage | null>
  }>>
}
export type PluginBackendScope = { owner: string | null; own<T>(): T; require<T>(token: CapabilityToken<T>): Promise<T> }
export type PluginServerModule = { id: string; profiles: Readonly<Record<string, AgentProfileAdapter>>; toolsets: readonly Toolset[]; createBackend(policies?: AppPolicies): Promise<PluginBackend>
  /** What the plugin keeps in a workspace, for Settings › Disk use (list, status, its own removal). */
  diskUse?: DiskUseProvider }

/** An executing plugin receives its private context and only its declared cross-plugin capabilities. */
export function createPluginBackends(manifests: readonly PluginManifest[], backends: readonly PluginBackend[]) {
  const owners = new Map<string, PluginBackend>()
  const subjects: Record<string, SubjectAdapter> = {}
  const capabilities = new Map<string, { owner: string; value: unknown }>()
  const attachments = new Map<string, { owner: string; adapter: PluginBackend['attachments'][string] }>()
  for (const backend of backends) {
    const manifest = manifests.find((manifest) => manifest.id === backend.id)
    if (!manifest || owners.has(backend.id)) throw new Error('A plugin backend must have one installed owner.')
    owners.set(backend.id, backend)
    for (const subject of backend.subjects) {
      if (!manifest.agents.some((agent) => agent.subject === subject.kind) || Object.hasOwn(subjects, subject.kind)) throw new Error(`Invalid or duplicate subject adapter: ${subject.kind}.`)
      subjects[subject.kind] = subject
    }
    for (const capability of backend.capabilities) {
      const key = `${capability.id}@${capability.version}`
      if (!manifest.capabilities.provides.some((item) => item.id === capability.id && item.version === capability.version) || capabilities.has(key)) throw new Error(`Invalid server capability registration: ${key}.`)
      capabilities.set(key, { owner: backend.id, value: capability.value })
    }
    for (const [kind, adapter] of Object.entries(backend.attachments)) {
      if (attachments.has(kind)) throw new Error(`Duplicate attachment adapter: ${kind}.`)
      attachments.set(kind, { owner: backend.id, adapter })
    }
  }
  function declaration(owner: string | null, token: { id: string; version: number }) {
    const manifest = manifests.find((manifest) => manifest.id === owner)
    if (!manifest || ![...manifest.capabilities.provides, ...manifest.capabilities.requires].some((item) => item.id === token.id && item.version === token.version)) throw new Error(`The executing plugin does not declare capability ${token.id}@${token.version}.`)
    const value = capabilities.get(`${token.id}@${token.version}`)
    if (!value) throw new PluginCapabilityUnavailableError(token.id)
    return value
  }
  return {
    subjects,
    scope(owner: string | null): PluginBackendScope {
      return {
        owner,
        own<T>(): T {
          const backend = owner ? owners.get(owner) : undefined
          if (!backend) throw new Error('A plugin implementation requires its executing owner context.')
          return backend.context as T
        },
        async require<T>(token: CapabilityToken<T>): Promise<T> {
          const value = declaration(owner, token)
          return value.value as T
        },
      }
    },
    async describeAttachment(owner: string | null, item: AgentAttachment, policies: AppPolicies): Promise<string> {
      // pictures of every plugin are the host's: no plugin owns the kind
      if (item.kind === 'picture') return (await import('~/server/pictures')).pictureAttachment.describe(item)
      const entry = attachments.get(item.kind)
      if (!entry) return `Attachment ${item.kind}: its plugin is unavailable.`
      declaration(owner, entry.adapter.capability)
      return entry.adapter.describe(item, policies)
    },
    /** The attachment's own picture, when its adapter has one; null when it has none or cannot be read. */
    async attachmentImage(owner: string | null, item: AgentAttachment, policies: AppPolicies): Promise<AgentImage | null> {
      if (item.kind === 'picture') return (await import('~/server/pictures')).pictureAttachment.image(item, policies)
      const entry = attachments.get(item.kind)
      if (!entry?.adapter.image) return null
      declaration(owner, entry.adapter.capability)
      return await entry.adapter.image(item, policies)
    },
  }
}
