import type { PluginManifest } from './contracts'

const identifier = /^[a-z][a-z0-9-]*$/
const capabilityId = /^[a-z][a-z0-9.-]*$/
const reservedPaths = ['/settings', '/api', '/health']
const intersects = (a: string, b: string) => a === b || a.startsWith(`${b}/`) || b.startsWith(`${a}/`)

/** Validate installed code declarations before they can claim platform routes or another plugin's APIs. */
export function validatePluginManifests(manifests: readonly PluginManifest[]): void {
  const ids = new Set<string>(), sections = new Set<string>(), paths: string[] = []
  const agents = new Set<string>(), subjects = new Map<string, string>(), modules = new Set<string>(), apiPaths: string[] = []
  const providers = new Map<string, string>(), storageRoots: string[] = []
  for (const plugin of manifests) {
    if (plugin.contractVersion !== 1) throw new Error(`Unsupported plugin host contract version: ${plugin.id}.`)
    if (!identifier.test(plugin.id) || ['workspace', 'settings'].includes(plugin.id) || ids.has(plugin.id)) throw new Error(`Invalid or duplicate plugin ID: ${plugin.id}.`)
    ids.add(plugin.id)
    if (!identifier.test(plugin.sectionId) || ['workspace', 'settings'].includes(plugin.sectionId) || sections.has(plugin.sectionId)) throw new Error(`Invalid or duplicate plugin section: ${plugin.sectionId}.`)
    sections.add(plugin.sectionId)
    if (!Number.isSafeInteger(plugin.version) || plugin.version < 1) throw new Error(`Invalid plugin version: ${plugin.id}.`)
    if (!['required', 'optional'].includes(plugin.workspace)) throw new Error(`Invalid workspace contract: ${plugin.id}.`)
    if (![plugin.colors?.light, plugin.colors?.dark].every((color) => typeof color === 'string' && /^#[0-9a-f]{6}$/i.test(color))) throw new Error(`Invalid plugin colors: ${plugin.id}.`)
    if (!/^\/[a-z][a-z0-9/-]*$/.test(plugin.basePath) || plugin.basePath.endsWith('/') || plugin.basePath.includes('//') || reservedPaths.some((path) => intersects(path, plugin.basePath)) || paths.some((path) => intersects(path, plugin.basePath))) throw new Error(`Invalid, reserved or overlapping plugin path: ${plugin.basePath}.`)
    paths.push(plugin.basePath)
    for (const route of plugin.legacyRoutes ?? []) {
      const pattern = /^\/[a-z0-9$][a-zA-Z0-9/$_-]*$/
      const inside = route.to === plugin.basePath || route.to.startsWith(`${plugin.basePath}/`)
      const carried = new Set(route.from.split('/').filter((segment) => segment.startsWith('$')))
      if (![route.from, route.to].every((path) => pattern.test(path) && !path.endsWith('/') && !path.includes('//')) || !inside || reservedPaths.some((path) => intersects(path, route.from))
        || route.to.split('/').some((segment) => segment.startsWith('$') && !carried.has(segment))) throw new Error(`Invalid legacy route of plugin ${plugin.id}: ${route.from} to ${route.to}.`)
    }
    for (const agent of plugin.agents) {
      if (!identifier.test(agent.id) || !identifier.test(agent.subject) || agents.has(agent.id)) throw new Error(`Invalid or duplicate plugin agent: ${agent.id}.`)
      if (!/^[a-z][a-z0-9/-]*\/\{subject\}\/[a-z0-9./-]+$/.test(agent.document)) throw new Error(`Invalid conversation document for plugin agent ${agent.id}.`)
      agents.add(agent.id)
      if (subjects.has(agent.subject) && subjects.get(agent.subject) !== plugin.id) throw new Error(`Agent subject ${agent.subject} has more than one owning plugin.`)
      subjects.set(agent.subject, plugin.id)
    }
    if (plugin.conductor) {
      if (plugin.conductor.contractVersion !== 1) throw new Error(`Unsupported Conductor half contract version: ${plugin.id}.`)
      for (const agent of plugin.conductor.agents) if (!plugin.agents.some((entry) => entry.id === agent)) throw new Error(`Plugin ${plugin.id} runs an undeclared agent in Conductor: ${agent}.`)
      for (const toolset of plugin.conductor.toolsets) if (!identifier.test(toolset)) throw new Error(`Invalid Conductor toolset id: ${toolset}.`)
    }
    for (const root of plugin.storage?.roots ?? []) {
      if (!/^[a-z0-9][a-z0-9._-]*(\/[a-z0-9][a-z0-9._-]*)*\/$/.test(root.prefix) || !['images', 'videos'].includes(root.area)) throw new Error(`Invalid storage root for plugin ${plugin.id}: ${root.prefix}.`)
      if (storageRoots.some((prefix) => prefix.startsWith(root.prefix) || root.prefix.startsWith(prefix))) throw new Error(`Overlapping storage root: ${root.prefix}.`)
      storageRoots.push(root.prefix)
    }
    for (const capability of plugin.capabilities.provides) {
      const key = `${capability.id}@${capability.version}`
      if (!capabilityId.test(capability.id) || !Number.isSafeInteger(capability.version) || capability.version < 1 || providers.has(key)) throw new Error(`Invalid or duplicate plugin capability: ${key}.`)
      providers.set(key, plugin.id)
    }
    for (const module of plugin.api.modules) {
      if (!module.startsWith(`src/plugins/${plugin.id}/`) || !module.endsWith('.ts') || module.includes('..') || module.includes('\\') || modules.has(module)) throw new Error(`Invalid plugin API module ownership: ${module}.`)
      modules.add(module)
    }
    for (const path of plugin.api.paths) {
      const normalized = path.replace(/\/$/, '')
      if (!/^\/api\/[a-z][a-z0-9/-]*\/$/.test(path) || path.includes('//') || ['/api/internal', '/api/workspace'].some((entry) => intersects(entry, normalized)) || apiPaths.some((entry) => intersects(entry, normalized))) throw new Error(`Invalid or overlapping plugin API path: ${path}.`)
      apiPaths.push(normalized)
    }
  }
  const dependencies = new Map<string, string[]>()
  for (const plugin of manifests) {
    const required = new Set<string>()
    const declared = new Set<string>()
    for (const capability of plugin.capabilities.requires) {
      const key = `${capability.id}@${capability.version}`
      if (!capabilityId.test(capability.id) || !Number.isSafeInteger(capability.version) || capability.version < 1 || declared.has(key)) throw new Error(`Invalid or duplicate capability requirement: ${key}.`)
      declared.add(key)
      const provider = providers.get(key)
      const otherVersion = [...providers.keys()].some((value) => value.startsWith(`${capability.id}@`))
      if (!provider && (!capability.optional || otherVersion)) throw new Error(`Plugin ${plugin.id} requires an unavailable capability version: ${key}.`)
      if (provider && provider !== plugin.id && !capability.optional) required.add(provider)
    }
    dependencies.set(plugin.id, [...required])
  }
  const active = new Set<string>(), complete = new Set<string>()
  function visit(id: string) {
    if (complete.has(id)) return
    if (active.has(id)) throw new Error('Required plugin capabilities contain a dependency cycle.')
    active.add(id)
    for (const dependency of dependencies.get(id) ?? []) visit(dependency)
    active.delete(id)
    complete.add(id)
  }
  for (const id of ids) visit(id)
}
