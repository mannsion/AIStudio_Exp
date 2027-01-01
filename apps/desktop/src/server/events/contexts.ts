import { createHash } from 'node:crypto'
import { processSingleton } from '~/server/process-singleton'
import { encodeJson, GLOBAL_CONFIG_KEY, isConfigKeySafe, workspaceConfigKey } from '../../../../../infrastructure/conductor/backplane/contract'
import type { EventTransport } from '../../../../../infrastructure/conductor/backplane/transport'

/**
 * Live Conductor contexts: the app publishes the effective AI configuration Conductor needs, without any
 * credential, to the event hub in Conductor as current values of its config keys:
 *
 * - `global.conductor`: providers (enabled, concurrency, base URL, whether a key exists), proxy agents'
 *   model/toolset choices, toolsets and the `app/conductor` policy;
 * - `workspace.<id>.conductor`: that workspace's agent choices, agent document references (id, path,
 *   version, content hash; never the text) and its effective policies.
 *
 * Each value carries a `revision` (content hash); unchanged values are not rewritten. Values are republished
 * on `settings.changed`, when a workspace opens (a session attaches) and after every reconnect to the hub; a
 * workspace's key is deleted when it locks or seals. API keys keep their direct authenticated push to
 * Conductor (ai-proxy/client.ts) and never pass through the hub.
 */

export type ContextSources = {
  global: () => Promise<Record<string, unknown>>
  /** null: the workspace is not open (no session to read its settings through). */
  workspace: (storeId: string) => Promise<Record<string, unknown> | null>
}

const revisionOf = (value: unknown) => createHash('sha256').update(JSON.stringify(value)).digest('hex').slice(0, 32)

export function createContextPublisher(transport: () => EventTransport | null, sources: ContextSources) {
  const published = new Map<string, string>() // key -> revision last written
  const workspaces = new Set<string>()
  // Conductor refuses a workspace's agent turns without its context, so a failure is never silent (once a minute per key)
  const reported = new Map<string, number>()
  const report = (key: string, error: unknown) => {
    if (Date.now() - (reported.get(key) ?? 0) < 60_000) return
    reported.set(key, Date.now())
    console.error(`[events] publishing the Conductor context ${key} failed: ${error instanceof Error ? error.message : String(error)}`)
  }

  async function put(key: string, value: Record<string, unknown> | null) {
    const target = transport()
    if (!target?.connected()) return
    if (value === null) {
      if (!published.has(key)) return
      published.delete(key)
      await target.kvDelete(key).catch(() => {})
      return
    }
    const revision = revisionOf(value)
    if (published.get(key) === revision) return
    await target.kvPut(key, encodeJson({ revision, at: Date.now(), ...value })).then(() => { published.set(key, revision) }, (error) => report(key, error))
  }

  const publisher = {
    async publishGlobal() {
      try { await put(GLOBAL_CONFIG_KEY, await sources.global()) } catch { /* settings unreadable (storage unavailable): nothing to publish */ }
    },
    async publishWorkspace(storeId: string) {
      if (!isConfigKeySafe(storeId)) return
      workspaces.add(storeId)
      let value: Record<string, unknown> | null = null
      try { value = await sources.workspace(storeId) } catch (error) { return report(workspaceConfigKey(storeId), error) }
      if (value) await put(workspaceConfigKey(storeId), { storeId, ...value })
    },
    async removeWorkspace(storeId: string) {
      if (!isConfigKeySafe(storeId)) return
      workspaces.delete(storeId)
      const target = transport()
      published.delete(workspaceConfigKey(storeId))
      if (target?.connected()) await target.kvDelete(workspaceConfigKey(storeId)).catch(() => {})
    },
    async removeAllWorkspaces() {
      for (const storeId of [...workspaces]) await publisher.removeWorkspace(storeId)
    },
    /** Global settings feed every workspace's effective configuration, so both are republished. */
    async republishAll() {
      await publisher.publishGlobal()
      for (const storeId of [...workspaces]) await publisher.publishWorkspace(storeId)
    },
    /** After a reconnect the hub may have restarted (its values are gone): forget what was written and republish. */
    async reconnected() {
      published.clear()
      await publisher.republishAll()
    },
    openWorkspaces: () => [...workspaces],
  }
  return publisher
}

export type ContextPublisher = ReturnType<typeof createContextPublisher>

/** Global context from the same builder that configures Conductor, with every credential replaced by a flag. */
async function globalContext(): Promise<Record<string, unknown>> {
  const { buildProxyConfig } = await import('~/server/ai-proxy/client')
  const { revision: _revision, providers, browser, ...rest } = await buildProxyConfig()
  return {
    ...rest,
    providers: providers.map(({ apiKey, ...provider }) => ({ ...provider, hasKey: Boolean(apiKey) })),
    browser: browser ? { baseUrl: browser.baseUrl, hasToken: Boolean(browser.token) } : null,
  }
}

/** A workspace's settings are read through a session attached to it (the settings engine resolves the
 * workspace store from the current session). */
async function workspaceContext(storeId: string): Promise<Record<string, unknown> | null> {
  const { sessionsOn, runWithSession } = await import('~/server/workspaces/sessions')
  const session = sessionsOn(storeId)[0]
  if (!session) return null
  const { settingsEngine } = await import('~/server/settings-engine/service')
  const { policiesFromDocuments } = await import('~/lib/policies/schema')
  const documents = await runWithSession(session.id, () => settingsEngine.snapshot('workspace'))
  const settings = documents.find((document) => document.id === 'workspace/settings')?.value
  const record = settings && typeof settings === 'object' ? settings as Record<string, unknown> : {}
  return {
    agentChoices: record.agents ?? {},
    nsfw: record.nsfw === true,
    agentDocs: documents.filter((document) => document.id.startsWith('agents/'))
      .map((document) => ({ id: document.id, path: document.path, version: document.version, hash: revisionOf(document.source) })),
    profiles: documents.filter((document) => document.id.startsWith('agents/profiles/')).map((document) => document.id.slice('agents/profiles/'.length)),
    policies: policiesFromDocuments(documents),
  }
}

const state = processSingleton<{ publisher: ContextPublisher | null }>('events.contexts', () => ({ publisher: null }))

/** The process's context publisher, bound to the bus transport. */
export async function contextPublisher(): Promise<ContextPublisher> {
  if (!state.publisher) {
    const { busTransport } = await import('./bus')
    state.publisher = createContextPublisher(busTransport, { global: globalContext, workspace: workspaceContext })
  }
  return state.publisher
}

/** Test-only. */
export function resetContextsForTests() {
  state.publisher = null
}
