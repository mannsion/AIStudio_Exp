import { test } from 'bun:test'
import { applyWorkQueue } from '../../src/lib/ai-queue/live.ts'
import type { HubEvent } from '../../src/lib/events/contract.ts'
import type { ImageJob } from '../../src/lib/image-runs/types.ts'
import type { WorkQueue } from '../../src/lib/ai-queue/types.ts'

/** Live events patch the cached AI queue; anything that changes what it lists asks for a refetch (undefined). */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const apply = (queue: WorkQueue, topic: HubEvent['topic'], payload: unknown) => applyWorkQueue!(queue, { scope: 'workspace:w1', topic, seq: 1, at: 0, payload } as HubEvent) as WorkQueue | undefined
const job = (ownerId: string, stage: string): ImageJob => ({ id: `${ownerId}-run`, ownerId, outputId: 'o', kind: 'generate', phase: 'running', running: true, stage, progress: { value: 3, max: 40 }, startedAt: 1, finishedAt: null, error: null })
const queue: WorkQueue = {
  at: 0, proxy: { ok: false, error: 'n/a' }, engine: { ok: true, lanes: [], workers: [], jobs: [] },
  agents: [{ sessionId: 'image-scratchpad:s1', profileId: 'image-scratchpad', profileName: 'Image agent', subjectLabel: 'S', href: '/images/s1', turn: null, queued: [] }],
  images: [{ job: job('s1', 'Queued'), ownerKind: 'image-session', label: 'S', href: '/images/s1' }],
}

test('run progress, engine jobs and running turns patch the queue in place', () => {
  const ran = apply(queue, 'image.run', job('s1', 'Sampling'))
  assert(ran?.images[0].job.stage === 'Sampling' && ran.images[0].label === 'S')
  const engine = apply(queue, 'queue.changed', { lanes: [{ lane: 'comfyui', capacity: 1, running: 1, queued: 0 }], workers: [{ worker: 'comfyui-video', up: true, video: true, running: null }], own: [], othersAhead: 0, at: 0 })
  assert(engine?.engine.ok && engine.engine.lanes.length === 1 && engine.engine.workers.length === 1)
  const turn = { id: 't', phase: 'working', running: true, startedAt: 1, finishedAt: null, activity: [{ status: 'running', label: 'Making an image' }], model: 'm', error: null }
  assert(apply(queue, 'agent.turn', { sessionId: 'image-scratchpad:s1', turn, queued: [] })?.agents[0].turn?.activity === 'Making an image')
})

test('a new owner, a new session, an idle session or model requests refetch the queue', () => {
  assert(apply(queue, 'image.run', job('other', 'Queued')) === undefined)
  assert(apply(queue, 'agent.turn', { sessionId: 'video-scratch:h1', turn: null, queued: [] }) === undefined)
  assert(apply(queue, 'agent.turn', { sessionId: 'image-scratchpad:s1', turn: null, queued: [] }) === undefined)
  assert(apply(queue, 'proxy.changed', {}) === undefined)
})
