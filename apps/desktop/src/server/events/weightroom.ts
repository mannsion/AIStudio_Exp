import { createClient } from '../../../../../infrastructure/weightroom/packages/client/mod'
import { processSingleton } from '~/server/process-singleton'
import { gatewayBaseUrl } from '~/server/services/local-service'
import { invalidateWeightroomAccess, weightroomAccess } from '~/server/weightroom/client'
import { resetWeightroomConfigurePushForTests, setWeightroomReachable, startWeightroomConfigurePush } from '~/server/weightroom/configure'
import { publish, subscribe } from './bus'

/**
 * Weightroom's own event stream (`/api/events`) relayed onto the bus as `weightroom.changed` on `global`, so
 * download progress and library changes reach the browser and the model gate without polling. The relay
 * follows the library's state from Conductor's `service.state`: it subscribes when Weightroom becomes healthy
 * (with fresh access, since a restarted library has a new token) and stops when it leaves. Each (re)connection
 * reports both kinds changed, so whatever happened while away is refetched. Bursts of job progress are
 * coalesced to one event per `RELAY_MS`.
 */

const RELAY_MS = 500
/** Retries of a refused access (2 s, doubling, at most 30 s apart). */
const RETRY_MS = 2_000
const RETRY_MAX_MS = 30_000
const SERVICE_ID = 'weightroom'

type Relay = { started: boolean; healthy: boolean; stop: (() => void) | null; generation: number; retry: ReturnType<typeof setTimeout> | null }
const relay = processSingleton<Relay>('events.weightroom', () => ({ started: false, healthy: false, stop: null, generation: 0, retry: null }))

export function startWeightroomRelay() {
  if (relay.started) return
  relay.started = true
  startWeightroomConfigurePush()
  let pending: { jobs: boolean; models: boolean } | null = null
  let timer: ReturnType<typeof setTimeout> | null = null
  const changed = (kind: { jobs?: boolean; models?: boolean }) => {
    pending = { jobs: Boolean(pending?.jobs || kind.jobs), models: Boolean(pending?.models || kind.models) }
    timer ??= setTimeout(() => { timer = null; const next = pending!; pending = null; publish('global', 'weightroom.changed', next) }, RELAY_MS)
  }
  async function follow(fresh: boolean, attempt = 0) {
    const generation = ++relay.generation
    if (relay.retry) { clearTimeout(relay.retry); relay.retry = null }
    relay.stop?.()
    relay.stop = null
    if (fresh) invalidateWeightroomAccess()
    const access = await weightroomAccess().catch(() => null)
    if (generation !== relay.generation) return
    if (!access) {
      // too early (the app's settings are not open yet, right after a start) or the library is restarting: try again,
      // later each time, while nothing newer took over; a healthy library never announces itself again
      const wait = Math.min(RETRY_MAX_MS, RETRY_MS * 2 ** Math.min(attempt, 6))
      relay.retry = setTimeout(() => { relay.retry = null; if (generation === relay.generation) void follow(true, attempt + 1) }, wait)
      return
    }
    relay.stop = createClient({ baseUrl: `${gatewayBaseUrl()}${access.routePath}`, token: access.token }).events((event) => {
      // each (re)connection: whatever changed meanwhile is refetched, and Weightroom gets the app's configuration
      if (event.type === 'connected') { changed({ jobs: true, models: true }); void setWeightroomReachable(true) }
      else if (event.type === 'job' || event.type === 'job.removed') changed({ jobs: true })
      else changed({ models: true })
    })
  }
  subscribe('global', undefined, (event) => {
    if (event.topic !== 'service.state') return
    const healthy = event.payload.services.some((service) => service.id === SERVICE_ID && service.state === 'healthy')
    if (healthy === relay.healthy) return
    relay.healthy = healthy
    if (healthy) void follow(true)
    else {
      relay.generation++; relay.stop?.(); relay.stop = null
      if (relay.retry) { clearTimeout(relay.retry); relay.retry = null }
      void setWeightroomReachable(false); changed({ jobs: true, models: true })
    }
  })
  // Conductor republishes `service.state` only on change; a library already running when the app starts is
  // followed at once (access fails harmlessly when it is not running).
  void follow(false)
}

/** Resolves at the next Weightroom change (or a resync of `global`), or when `signal` aborts. */
export function nextWeightroomChange(signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const done = () => { subscription.unsubscribe(); signal.removeEventListener('abort', done); resolve() }
    const subscription = subscribe('global', undefined, (event) => { if (event.topic === 'weightroom.changed' || event.topic === 'resync') done() })
    signal.addEventListener('abort', done, { once: true })
    if (signal.aborted) done()
  })
}

/** Test-only. */
export function resetWeightroomRelayForTests() {
  relay.stop?.()
  if (relay.retry) clearTimeout(relay.retry)
  Object.assign(relay, { started: false, healthy: false, stop: null, generation: relay.generation + 1, retry: null })
  resetWeightroomConfigurePushForTests()
}
