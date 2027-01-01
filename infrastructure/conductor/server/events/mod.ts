import type { SetupWorkflow } from '../../contracts/setup-status.ts'
import type { ControlPlane } from '../control/types.ts'
import { createLiveContexts, type LiveContexts } from './contexts.ts'
import { createEventPublisher, observeJobPreviews, observeJobs, observeProxyQueue, observeRuntime, withSetupEvents, type EventPublisher } from './publisher.ts'
import type { EventTransport } from '../../backplane/transport.ts'
import { eventSubject } from '../../backplane/contract.ts'
import type { RuntimeChanges } from '../control/changes.ts'

/**
 * Conductor's event wiring: its in-process client of the hub, the event publisher and the live contexts. Other
 * modules use the accessors below; both work (as no-ops / empty) before events start.
 */

type JobStore = Parameters<typeof observeJobs>[1] & Parameters<typeof observeJobPreviews>[1] & { cancelWorkspace(workspaceId: string): number }

const state: { publisher: EventPublisher; contexts: LiveContexts | null; stops: Array<() => void> } = {
  publisher: createEventPublisher(() => null),
  contexts: null,
  stops: [],
}

/** Publish Conductor's topics (`publish`, `publishOnChange`) on the shared backplane. */
export function eventPublisher(): EventPublisher {
  return state.publisher
}

/** The live per-workspace AI contexts the app hands over (config keys); null until events start. */
export function liveContexts(): LiveContexts | null {
  return state.contexts
}

/** Model request queue changes are announced at most this often. */
const PROXY_EVENT_MS = 250

export function startConductorEvents(input: { transport: EventTransport; jobs: JobStore; changes: RuntimeChanges; queue?: { onChange(listener: () => void): () => void }; control?: ControlPlane; setup?: SetupWorkflow; onPeer?: (listener: () => void) => () => void }): { setup?: SetupWorkflow; stop: () => void } {
  stopConductorEvents()
  const { transport, jobs } = input
  const publisher = createEventPublisher(() => transport)
  const contexts = createLiveContexts(transport, { onRemoved: (workspaceId) => {
    jobs.cancelWorkspace(workspaceId)
    publisher.forgetScope(`workspace:${workspaceId}`)
  } })
  state.publisher = publisher
  state.contexts = contexts
  const jobEvents = observeJobs(publisher, jobs, () => contexts.workspaces())
  const stopPreviews = observeJobPreviews(publisher, jobs)
  const runtime = observeRuntime(publisher, { status: input.control ? () => input.control!.status() : undefined, setup: input.setup }, input.changes)
  state.stops.push(
    contexts.stop,
    jobEvents.stop,
    stopPreviews,
    runtime.stop,
    // The app's settings becoming readable or changing, and Weightroom's jobs and library (the app relays its stream).
    contexts.onChange((key) => { if (key === 'global') input.changes.notify(); else jobEvents.refresh() }),
    transport.listen(eventSubject('global', 'weightroom.changed'), () => input.changes.notify()),
    transport.onStatus((connected) => { if (connected) { publisher.forget(); jobEvents.refresh(); runtime.refresh() } }),
    // a client that just connected missed everything before: publish current state again (fire and forget, no replay)
    ...(input.onPeer ? [input.onPeer(() => { publisher.forget(); jobEvents.refresh(); runtime.refresh() })] : []),
    ...(input.queue ? [observeProxyQueue(publisher, input.queue, PROXY_EVENT_MS)] : []),
  )
  const setupEvents = input.setup ? withSetupEvents(input.setup, publisher, input.changes) : null
  if (setupEvents) state.stops.push(setupEvents.stop)
  return { setup: setupEvents?.setup, stop: stopConductorEvents }
}

export function stopConductorEvents() {
  for (const stop of state.stops.splice(0)) stop()
  state.contexts = null
  state.publisher = createEventPublisher(() => null)
}
