import { test } from 'bun:test'
import { createTestHub } from '../backplane/testing.ts'
import { createLiveContexts } from '../server/events/contexts.ts'
import { createEventPublisher, observeJobs, observeProxyQueue, observeRuntime, withSetupEvents } from '../server/events/publisher.ts'
import { decodeJson, encodeJson, parseEventSubject } from '../backplane/contract.ts'
import { createRuntimeChanges } from '../server/control/changes.ts'
import type { JobQueueView, JobRecord } from '../contracts/jobs.ts'
import type { ControlStatus } from '../server/control/types.ts'
import type { SetupWorkflow } from '../contracts/setup-status.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const tick = () => new Promise((resolve) => setTimeout(resolve, 0))
const topics = (hub: ReturnType<typeof createTestHub>) => hub.messages.map((message) => { const route = parseEventSubject(message.subject)!; return `${route.scope} ${route.topic}` })

test('the publisher dedupes per scope+topic, drops while the hub is down and republishes after forget', async () => {
  const hub = createTestHub()
  const publisher = createEventPublisher(() => hub.client())
  publisher.publishOnChange('global', 'setup.state', { complete: true, ready: true, revision: 'r' })
  publisher.publishOnChange('global', 'setup.state', { complete: true, ready: true, revision: 'r' })
  await tick()
  assert(hub.messages.length as number === 1)
  hub.setConnected(false)
  publisher.publishOnChange('global', 'setup.state', { complete: true, ready: false, revision: 'r' })
  hub.setConnected(true)
  await tick()
  assert(hub.messages.length as number === 1, 'dropped while down, not remembered')
  publisher.publishOnChange('global', 'setup.state', { complete: true, ready: false, revision: 'r' })
  publisher.forget()
  publisher.publishOnChange('global', 'setup.state', { complete: true, ready: false, revision: 'r' })
  await tick()
  assert(hub.messages.length as number === 3)
  assert(decodeJson<{ payload: { ready: boolean } }>(hub.messages[2].data).payload.ready === false)
})

test('runtime observation publishes on change events only, and probes only while a service is starting or loading', async () => {
  const hub = createTestHub()
  const publisher = createEventPublisher(() => hub.client())
  const changes = createRuntimeChanges(5)
  let state = 'healthy'
  let progress = 'idle'
  let reads = 0
  const status = async () => { reads++; return ({ docker: { state: 'available', message: null }, services: [{ id: 'comfyui', state }], operation: null, bootstrapServices: [], pollMs: 5, network: { app: '', gateway: '', notice: null } }) as unknown as ControlStatus }
  const runtime = observeRuntime(publisher, { status, setup: { access: async () => ({ complete: true, ready: state === 'healthy' }), progress: () => progress } }, changes)
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert(JSON.stringify(topics(hub)) === JSON.stringify(['global service.state', 'global setup.state']))
  assert(reads === 1, `steady state is not polled (${reads} reads)`)
  progress = 'installing'
  changes.notify()
  await new Promise((resolve) => setTimeout(resolve, 10))
  assert(topics(hub).at(-1) === 'global setup.state', 'setup progress changes the revision')
  state = 'model-loading'
  changes.notify()
  await new Promise((resolve) => setTimeout(resolve, 40))
  assert(reads > 4, 'a loading service is probed')
  state = 'healthy'
  await new Promise((resolve) => setTimeout(resolve, 20))
  const settled = reads
  await new Promise((resolve) => setTimeout(resolve, 30))
  assert(reads === settled, 'probing stops once nothing is transitional')
  runtime.stop()
})

test('setup events: gpu status publishes on changes and reads without starting a discovery, and setup changes are runtime changes', async () => {
  const hub = createTestHub()
  const publisher = createEventPublisher(() => hub.client())
  const changes = createRuntimeChanges(5)
  let notified = 0 as number
  changes.onChange(() => { notified++ })
  let calls = 0 as number
  let discovery = { inventory: null, progress: null as null | { phase: string; message: string } }
  const setup = { gpus: () => { calls++; return discovery }, discovered: () => discovery, install: async () => ({ ready: false }) } as unknown as SetupWorkflow
  const events = withSetupEvents(setup, publisher, changes)
  assert(calls === 0)
  discovery = { inventory: null, progress: { phase: 'checking', message: 'Checking' } }
  changes.notify()
  await tick()
  assert(calls === 0 && topics(hub)[0] === 'global gpu.inventory', 'published from the change, without a discovery')
  const before = notified
  await events.setup.install()
  assert(notified === before + 1, 'a setup change is a runtime change')
  events.stop()
})

test('job changes publish queue.changed and job.state per open workspace', async () => {
  const hub = createTestHub()
  const publisher = createEventPublisher(() => hub.client())
  const listeners = new Set<() => void>()
  let job: JobRecord = { id: 'j1', workspaceId: 'w1', parentId: null, lane: 'comfyui', worker: null, state: 'queued', queuedAt: 1, startedAt: null, finishedAt: null, progress: null, error: null, retryable: false, collected: false }
  let at = 0
  const jobs = {
    onChange(listener: () => void) { listeners.add(listener); return () => listeners.delete(listener) },
    view: (workspaceId: string) => ({ at: ++at, lanes: [], own: workspaceId === 'w1' ? [job] : [], othersAhead: 0 }) as unknown as JobQueueView,
  }
  const observer = observeJobs(publisher, jobs, () => ['w1', 'w2'])
  for (const listener of listeners) listener()
  for (const listener of listeners) listener() // coalesced
  await tick()
  await tick()
  assert(JSON.stringify(topics(hub)) === JSON.stringify(['workspace:w1 queue.changed', 'workspace:w1 job.state', 'workspace:w2 queue.changed']))
  for (const listener of listeners) listener() // nothing changed but the timestamp
  await tick(); await tick()
  assert(hub.messages.length as number === 3)
  job = { ...job, state: 'running', startedAt: 2 }
  for (const listener of listeners) listener()
  await tick(); await tick()
  assert(JSON.stringify(topics(hub).slice(3)) === JSON.stringify(['workspace:w1 queue.changed', 'workspace:w1 job.state']))
  observer.stop()
})

test('model request queue changes publish one detail-free proxy.changed per throttle window', async () => {
  const hub = createTestHub()
  const publisher = createEventPublisher(() => hub.client())
  const listeners = new Set<() => void>()
  const stop = observeProxyQueue(publisher, { onChange(listener) { listeners.add(listener); return () => listeners.delete(listener) } }, 30)
  for (let i = 0; i < 5; i++) for (const listener of listeners) listener()
  await new Promise((resolve) => setTimeout(resolve, 10))
  assert(JSON.stringify(topics(hub)) === JSON.stringify(['global proxy.changed']))
  for (const listener of listeners) listener()
  assert(hub.messages.length as number === 1, 'throttled')
  await new Promise((resolve) => setTimeout(resolve, 60))
  assert(JSON.stringify(topics(hub)) === JSON.stringify(['global proxy.changed', 'global proxy.changed']))
  stop()
  assert(listeners.size === 0)
})

test('live contexts follow the KV bucket: one per workspace, immutable snapshots, removal cancels', async () => {
  const hub = createTestHub()
  const app = hub.client()
  await app.kvPut('global.conductor', encodeJson({ revision: 'g1', providers: [] }))
  const removed: string[] = []
  const contexts = createLiveContexts(hub.client(), { onRemoved: (id) => removed.push(id) })
  assert(contexts.global()?.revision === 'g1')
  await app.kvPut('workspace.w1.conductor', encodeJson({ revision: 'a', agentChoices: {} }))
  const captured = contexts.workspace('w1')!
  await app.kvPut('workspace.w1.conductor', encodeJson({ revision: 'b', agentChoices: {} }))
  assert(captured.revision === 'a' && Object.isFrozen(captured), 'in-flight work keeps its captured revision')
  assert(contexts.workspace('w1')?.revision === 'b' && JSON.stringify(contexts.workspaces()) === '["w1"]')
  await app.kvPut('workspace.w1.conductor', encodeJson({ notAContext: true }))
  assert(contexts.workspace('w1')?.revision === 'b', 'a malformed value keeps the last good context')
  await app.kvDelete('workspace.w1.conductor')
  assert(contexts.workspace('w1') === null && JSON.stringify(removed) === '["w1"]')
  contexts.stop()
})
