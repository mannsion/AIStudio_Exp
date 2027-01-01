import bootstrap from '../../../../../infrastructure/configuration/bootstrap/startup.json' with { type: 'json' }
import type { ControlService } from '../../../../../infrastructure/conductor/server/control/types'
import { subscribe } from '../events/bus'
import { processSingleton } from '../process-singleton'
import { conductorControl } from '../startup/conductor'

/** States a service is on its way out of by itself: wait, never start it again. */
const COMING = new Set<ControlService['state']>(['starting', 'model-loading'])
/** States Conductor's start brings a local service out of (a stopped container is recreated with the saved settings). */
const STARTABLE = new Set<ControlService['state']>(['stopped', 'missing', 'unhealthy'])

const pending = processSingleton('services.ensure', () => new Map<string, Promise<void>>())

const label = (id: string) => bootstrap.services.find((service) => service.id === id)?.label ?? id

/**
 * Makes sure a local managed service answers before work is sent to it (the video engine, the media service, the image
 * engine): healthy returns at once; stopped is started through Conductor and waited for (its `service.state` events,
 * within the catalog's readiness limit); one start is shared by every job waiting on the same service. A service turned
 * off or not set up fails with what to do instead of the gateway's bare 503.
 */
export function ensureServiceRunning(id: string, options: { signal?: AbortSignal; onStarting?: () => void } = {}): Promise<void> {
  let shared = pending.get(id)
  if (!shared) {
    const attempt = bringUp(id, options.onStarting).finally(() => { if (pending.get(id) === attempt) pending.delete(id) })
    pending.set(id, attempt)
    shared = attempt
  } else options.onStarting?.()
  // a caller that gives up stops waiting; the start it shares with others goes on
  const signal = options.signal
  if (!signal) return shared
  signal.throwIfAborted()
  return Promise.race([shared, new Promise<never>((_, reject) => signal.addEventListener('abort', () => reject(new DOMException('Cancelled', 'AbortError')), { once: true }))])
}

async function stateOf(id: string): Promise<ControlService | null> {
  return (await conductorControl.status()).services.find((service) => service.id === id) ?? null
}

async function bringUp(id: string, onStarting?: () => void): Promise<void> {
  const name = label(id)
  let service: ControlService | null
  // without Conductor's status there is nothing to bring up: the job itself reports Conductor being away
  try { service = await stateOf(id) } catch { return }
  if (!service) return
  if (service.state === 'healthy') return
  if (service.state === 'disabled' || service.mode !== 'local') throw new Error(`${name} is turned off. Turn it on in Settings › Setup and services.`)
  if (service.state === 'needs-configuration' || service.state === 'unavailable') throw new Error(`${name} cannot start: ${service.detail}`)
  onStarting?.()
  // follow its state from now on, so a change between the check and the wait is never missed
  let settle: (() => void) | null = null
  let fail: ((error: Error) => void) | null = null
  const ready = new Promise<void>((resolve, reject) => { settle = resolve; fail = reject })
  const { unsubscribe } = subscribe('global', undefined, (event) => {
    if (event.topic !== 'service.state') return
    const next = event.payload.services.find((entry) => entry.id === id)
    if (next?.state === 'healthy') settle?.()
  })
  const timer = setTimeout(() => fail?.(new Error(`${name} did not start within ${Math.round(bootstrap.timings.readinessTimeoutMs / 60_000)} minutes. Check it in Settings › Setup and services.`)), bootstrap.timings.readinessTimeoutMs)
  try {
    service = await stateOf(id)
    if (service?.state === 'healthy') return
    if (service && STARTABLE.has(service.state) && !COMING.has(service.state)) {
      for (let tries = 0; ; tries++) {
        try { await conductorControl.start({ services: [id] }); break } catch (error) {
          // another stack operation (a GPU swap, setup) holds Conductor's reservation: it may be starting this very service
          if (tries >= 5 || !(error instanceof Error) || !/still running/i.test(error.message)) throw new Error(`${name} could not start: ${error instanceof Error ? error.message : String(error)}`)
          await new Promise((resolve) => setTimeout(resolve, 2_000))
          if ((await stateOf(id))?.state === 'healthy') return
        }
      }
    }
    await ready
  } finally {
    clearTimeout(timer)
    unsubscribe()
  }
}
