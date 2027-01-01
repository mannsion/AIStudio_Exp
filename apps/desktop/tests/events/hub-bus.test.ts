import { test } from 'bun:test'
import { attachBusTransport, currentSeq, publish, resetBusForTests, subscribe } from '../../src/server/events/bus.ts'
import { createTestHub } from '../../../../infrastructure/conductor/backplane/testing.ts'
import { encodeJson, eventSubject } from '../../../../infrastructure/conductor/backplane/contract.ts'
import type { HubEvent } from '../../src/lib/events/contract.ts'

/** The app's bus on the event hub in Conductor: fire and forget, nothing kept, reconnects resync. */
function assert(value: unknown, message = 'Assertion failed'): asserts value { if (!value) throw new Error(message) }
const settle = () => new Promise((resolve) => setTimeout(resolve, 0))

test('publishes go through the hub and come back to the scope\'s subscribers, in order', async () => {
  resetBusForTests()
  const hub = createTestHub()
  attachBusTransport(hub.client())
  const received: HubEvent[] = []
  subscribe('global', undefined, (event) => received.push(event))
  assert(publish('global', 'resync', {}) === null, 'a hub publish has no local seq')
  publish('workspace:a', 'resync', {})
  publish('global', 'settings.changed', { ids: ['app/ui'] })
  await settle()
  assert(hub.messages.map((message) => message.subject).join() === 'aistudio.global.resync,aistudio.workspace:a.resync,aistudio.global.settings.changed')
  assert(received.length === 2 && received[1].seq > received[0].seq && received[0].topic === 'resync' && received[1].topic === 'settings.changed', 'ordered, with gaps where other scopes published')
  assert(currentSeq('workspace:a') > 0)
  resetBusForTests()
})

test('another producer (Conductor) publishing into the hub reaches bus subscribers', async () => {
  resetBusForTests()
  const hub = createTestHub()
  attachBusTransport(hub.client())
  const received: HubEvent[] = []
  subscribe('workspace:w1', undefined, (event) => received.push(event))
  await hub.client().publish(eventSubject('workspace:w1', 'queue.changed'), encodeJson({ at: 5, payload: { at: 5, lanes: [], workers: [], own: [], othersAhead: 0 } }))
  assert(received.length === 1 && received[0].topic === 'queue.changed' && received[0].at === 5)
  resetBusForTests()
})

test('a message outside the contract (malformed payload, unknown topic) never reaches subscribers', async () => {
  resetBusForTests()
  const hub = createTestHub()
  attachBusTransport(hub.client())
  const received: HubEvent[] = []
  subscribe('workspace:w1', undefined, (event) => received.push(event))
  await hub.client().publish(eventSubject('workspace:w1', 'queue.changed'), encodeJson({ at: 5, payload: { own: 'nope' } }))
  await hub.client().publish('aistudio.workspace:w1.made.up', encodeJson({ at: 5, payload: {} }))
  await hub.client().publish(eventSubject('workspace:w1', 'job.state'), encodeJson({ at: 6, payload: { jobId: 'j', lane: 'comfyui', worker: 'comfyui', state: 'running', progress: null, error: null } }))
  assert(received.length === 1 && received[0].topic === 'job.state', 'only the well-formed event arrives')
  resetBusForTests()
})

test('nothing is kept: an event before a tab subscribes is gone, and a tab that missed events refetches', async () => {
  resetBusForTests()
  const hub = createTestHub()
  attachBusTransport(hub.client())
  const producer = hub.client()
  await producer.publish(eventSubject('global', 'resync'), encodeJson({ at: 1, payload: {} }))
  const first = currentSeq('global')
  await producer.publish(eventSubject('global', 'resync'), encodeJson({ at: 2, payload: {} }))
  const late: HubEvent[] = []
  const fresh = subscribe('global', undefined, (event) => late.push(event))
  assert(fresh.kind === 'replay' && fresh.events.length === 0 && late.length === 0, 'a new subscriber gets only what comes next')
  const behind = subscribe('global', first, () => {})
  assert(behind.kind === 'snapshot-required' && behind.seq === currentSeq('global'), 'one that missed an event is told to refetch')
  resetBusForTests()
})

test('hub unreachable: the bus keeps working in-process, then every listening scope resyncs when it returns', async () => {
  resetBusForTests()
  const hub = createTestHub()
  attachBusTransport(hub.client())
  const received: HubEvent[] = []
  subscribe('workspace:w1', undefined, (event) => received.push(event))
  publish('workspace:w1', 'files.changed', { paths: ['a'] })
  await settle()
  hub.setConnected(false)
  const local = publish('workspace:w1', 'files.changed', { paths: ['b'] })
  assert(local !== null && received.length === 2, 'delivered in-process while the hub is unreachable')
  hub.setConnected(true)
  await settle()
  const last = received.at(-1)!
  assert(last.topic === 'resync' && last.scope === 'workspace:w1', 'listeners resync when the hub returns')
  assert(hub.messages.some((message) => message.subject === 'aistudio.global.resync'), 'global resync goes through the hub')
  resetBusForTests()
})
