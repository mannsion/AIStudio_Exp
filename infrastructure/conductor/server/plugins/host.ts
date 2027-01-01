import type { AgentPlugin, AnyPlugin, MiddlewarePlugin, PluginKind, ProviderPlugin } from '../../contracts/plugins.ts'
import { validatePluginManifest } from '../../contracts/plugins.ts'

/**
 * Conductor's plugin host: validated registration plus init/dispose
 * lifecycle for built-in plugins (provider dialects, middleware, agent toolsets). No dynamic
 * remote loading: every plugin is constructed from code; `builtins.ts`
 * registers the built-in set synchronously when a queue/job store is created.
 */

export type PluginHost = {
  /** Validates the manifest, runs init(), and makes the plugin visible to get()/list(). Re-registering
   * the same id disposes the previous instance first. */
  register(plugin: AnyPlugin): Promise<void>
  /** Synchronous registration for built-ins whose init() (if any) is synchronous. */
  registerBuiltin(plugin: AnyPlugin): void
  get(id: string): AnyPlugin | undefined
  provider(id: string): ProviderPlugin | undefined
  list(kind?: PluginKind): AnyPlugin[]
  providers(): ProviderPlugin[]
  middleware(): MiddlewarePlugin[]
  /** Agent plugins: AI-only toolsets agent turns may be offered. */
  agents(): AgentPlugin[]
  /** The toolset with this id across agent plugins. */
  agentToolset(id: string): AgentPlugin['capabilities']['toolsets'][number] | undefined
  /** Disposes every registered plugin, in reverse registration order. Never throws. */
  disposeAll(): Promise<void>
}

export function createPluginHost(): PluginHost {
  const plugins = new Map<string, AnyPlugin>()
  const order: string[] = []

  async function disposeOne(id: string) {
    const existing = plugins.get(id)
    if (!existing) return
    try { await existing.dispose?.() } catch { /* a broken plugin must not block replacement */ }
  }

  return {
    async register(plugin) {
      validatePluginManifest(plugin)
      await disposeOne(plugin.id)
      try {
        await plugin.init?.()
      } catch (error) {
        throw new Error(`Plugin "${plugin.id}" failed to initialize: ${error instanceof Error ? error.message : String(error)}`)
      }
      if (!plugins.has(plugin.id)) order.push(plugin.id)
      plugins.set(plugin.id, plugin)
    },
    registerBuiltin(plugin) {
      validatePluginManifest(plugin)
      if (plugins.has(plugin.id)) throw new Error(`Built-in plugin "${plugin.id}" is already registered.`)
      const result = plugin.init?.()
      if (result instanceof Promise) throw new Error(`Built-in plugin "${plugin.id}" must initialize synchronously.`)
      order.push(plugin.id)
      plugins.set(plugin.id, plugin)
    },
    get(id) {
      return plugins.get(id)
    },
    provider(id) {
      const plugin = plugins.get(id)
      return plugin?.kind === 'provider' ? plugin : undefined
    },
    list(kind) {
      const all = order.map((id) => plugins.get(id)).filter((plugin): plugin is AnyPlugin => !!plugin)
      return kind ? all.filter((plugin) => plugin.kind === kind) : all
    },
    providers() {
      return order.map((id) => plugins.get(id)).filter((plugin): plugin is ProviderPlugin => plugin?.kind === 'provider')
    },
    middleware() {
      return order.map((id) => plugins.get(id)).filter((plugin): plugin is MiddlewarePlugin => plugin?.kind === 'middleware')
    },
    agents() {
      return order.map((id) => plugins.get(id)).filter((plugin): plugin is AgentPlugin => plugin?.kind === 'agent')
    },
    agentToolset(id) {
      for (const plugin of order.map((key) => plugins.get(key))) {
        if (plugin?.kind !== 'agent') continue
        const found = plugin.capabilities.toolsets.find((toolset) => toolset.id === id)
        if (found) return found
      }
      return undefined
    },
    async disposeAll() {
      for (const id of [...order].reverse()) await disposeOne(id)
      plugins.clear()
      order.length = 0
    },
  }
}
