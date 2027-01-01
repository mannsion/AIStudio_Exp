import { processSingleton } from '~/server/process-singleton'
import { attachBusTransport, busTransport, publish, setScopeAuthorizer } from './bus'
import type { EventScope } from '~/lib/events/contract'
import { GLOBAL_STORE_ID } from '~/lib/storage/types'

/**
 * Bridges app-side state sources into the bus (the storage service's file changes, tab attachments) and
 * moves the bus onto the event hub in Conductor. Conductor publishes its own topics straight into the hub (each topic has one
 * publisher, infrastructure/conductor/backplane/contract.ts), so the app never polls Conductor; image runs
 * follow its `job.state` (src/server/comfy/client.ts). The app also keeps Conductor's live contexts in the
 * hub as current config values (contexts.ts) and relays Weightroom's own events as `weightroom.changed` (weightroom.ts).
 */

type State = { started: boolean; unsubscribe: (() => void) | null }
const state = processSingleton<State>('events.sources', () => ({ started: false, unsubscribe: null }))

function settingsId(path: string) {
  return path.replace(/^settings\//, '').replace(/\.(json|md)$/, '')
}

/** Splits written paths into settings documents vs. everything else and publishes each kind on `scope`. */
function publishPaths(scope: EventScope, paths: string[]) {
  const settings = paths.filter((path) => path.startsWith('settings/'))
  const rest = paths.filter((path) => !path.startsWith('settings/'))
  if (settings.length) publish(scope, 'settings.changed', { ids: settings.map(settingsId) })
  if (rest.length) publish(scope, 'files.changed', { paths: rest })
  return settings.length > 0
}

/**
 * Storage bridge: subscribes to the storage service's changes directly (rather than through `workspaces/session.ts`, which
 * only tracks the *requesting* tab's single active store) so every currently open workspace gets its own
 * `workspace:<storeId>` scope — isolation holds regardless of how many workspaces are open at once. Global
 * events never carry workspace paths or ids.
 */
export async function startEventSources() {
  if (state.started) return
  state.started = true
  const { authorizeScope } = await import('~/server/workspaces/session')
  setScopeAuthorizer((sessionId, scope) => authorizeScope(sessionId, scope))

  if (!busTransport()) {
    const { createAppEventTransport } = await import('./hub-socket')
    attachBusTransport(createAppEventTransport())
  }
  const { contextPublisher } = await import('./contexts')
  const contexts = await contextPublisher()
  busTransport()?.onStatus((connected) => { if (connected) void contexts.reconnected() })

  const { storage } = await import('~/server/storage/service')
  state.unsubscribe = storage.onChange(({ store, paths }) => {
    if (store === GLOBAL_STORE_ID) { if (publishPaths('global', paths)) void contexts.republishAll() }
    else if (publishPaths(`workspace:${store}`, paths)) void contexts.publishWorkspace(store)
  })

  const { allSessions, onSessionAttachment } = await import('~/server/workspaces/sessions')
  onSessionAttachment((sessionId, storeId) => {
    if (storeId) publish(`session:${sessionId}`, 'session.attached', { sessionId, storeId })
    else publish(`session:${sessionId}`, 'session.detached', { sessionId, storeId: null })
    if (storeId) void contexts.publishWorkspace(storeId)
  })
  // Workspaces attached while this was starting: publish now if connected, otherwise the status listener
  // above republishes every registered workspace once the hub connects.
  for (const storeId of new Set(allSessions().flatMap((session) => session.storeId ? [session.storeId] : []))) void contexts.publishWorkspace(storeId)
  void contexts.publishGlobal()

  const { startWeightroomRelay } = await import('./weightroom')
  startWeightroomRelay()
}

/** Test-only. */
export async function resetSourcesForTests() {
  state.unsubscribe?.()
  ;(await import('./weightroom')).resetWeightroomRelayForTests()
  state.started = false
  state.unsubscribe = null
}
