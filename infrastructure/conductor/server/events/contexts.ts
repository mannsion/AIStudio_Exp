import { decodeJson, GLOBAL_CONFIG_KEY, WORKSPACE_CONFIG_KEYS, workspaceOfConfigKey } from '../../backplane/contract.ts'
import type { EventTransport } from '../../backplane/transport.ts'

/**
 * Live contexts: the app hands the hub each open workspace's effective AI configuration (and the global one),
 * without credentials (apps/desktop/src/server/events/contexts.ts), as current values of its config keys.
 * Conductor watches the keys and keeps one context per open workspace. Work captures the context it
 * starts with (`workspace(id)` returns an immutable snapshot); new work reads the latest. A deleted key
 * means the workspace locked or sealed: the context is dropped and `onRemoved` cancels its work.
 */

export type LiveContext = { revision: string; at: number; kvRevision: number; [field: string]: unknown }

export type LiveContexts = {
  global(): LiveContext | null
  workspace(workspaceId: string): LiveContext | null
  workspaces(): string[]
  onChange(listener: (key: 'global' | { workspaceId: string }) => void): () => void
  stop(): void
}

export function createLiveContexts(transport: EventTransport, options: { onRemoved?: (workspaceId: string) => void } = {}): LiveContexts {
  let global: LiveContext | null = null
  const workspaces = new Map<string, LiveContext>()
  const listeners = new Set<(key: 'global' | { workspaceId: string }) => void>()
  const notify = (key: 'global' | { workspaceId: string }) => { for (const listener of [...listeners]) { try { listener(key) } catch { /* never breaks the watch */ } } }

  function parse(value: Uint8Array, kvRevision: number): LiveContext | null {
    try {
      const parsed = decodeJson<Record<string, unknown>>(value)
      if (!parsed || typeof parsed !== 'object' || typeof parsed.revision !== 'string') return null
      return Object.freeze({ ...parsed, revision: parsed.revision, at: typeof parsed.at === 'number' ? parsed.at : 0, kvRevision }) as LiveContext
    } catch { return null }
  }

  const stopGlobal = transport.kvWatch(GLOBAL_CONFIG_KEY, (change) => {
    if (change.value) { const context = parse(change.value, change.revision); if (!context) return; global = context } else global = null
    notify('global')
  })
  const stopWorkspaces = transport.kvWatch(WORKSPACE_CONFIG_KEYS, (change) => {
    const workspaceId = workspaceOfConfigKey(change.key)
    if (!workspaceId) return
    if (change.value) {
      const context = parse(change.value, change.revision)
      if (!context) return // malformed value: keep the last good context
      workspaces.set(workspaceId, context)
    } else if (workspaces.delete(workspaceId)) options.onRemoved?.(workspaceId)
    notify({ workspaceId })
  })

  return {
    global: () => global,
    workspace: (workspaceId) => workspaces.get(workspaceId) ?? null,
    workspaces: () => [...workspaces.keys()],
    onChange(listener) { listeners.add(listener); return () => { listeners.delete(listener) } },
    stop() { stopGlobal(); stopWorkspaces() },
  }
}
