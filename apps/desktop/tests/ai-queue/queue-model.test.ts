import { test } from 'bun:test'
import {
  actionsEqual,
  agentSessionIds,
  groupRequestsByLane,
  isAgentActive,
  isPendingAction,
  jobLaneLabel,
  laneModeLabel,
  queueBadgeCount,
  queueCounts,
  queueSummaryText,
  requestSessionLabel,
  requestStateLabel,
  turnActivityLabel,
  unassignedRequests,
  visibleAgents,
  visibleImages,
  visibleRequests,
  visibleRuns,
  workerDoing,
  workerLabel,
} from '../../src/components/ai-queue/queue-model.ts'
import type { AgentSessionWork, ImageRunWork, WorkQueue } from '../../src/lib/ai-queue/types.ts'
import { TEST_POLICIES } from '../support/settings.ts'
import type { ProxyAgentRun, ProxyLane, ProxyRequest, ProxySession } from '../../../../../infrastructure/conductor/server/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
function assertEquals(actual: unknown, expected: unknown, message?: string) {
  assert(JSON.stringify(actual) === JSON.stringify(expected), message ?? `expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`)
}

function request(overrides: Partial<ProxyRequest> = {}): ProxyRequest {
  return {
    id: 'req-1', sessionId: null, turnId: null, provider: 'openai', model: 'gpt-5', endpoint: 'chat/completions',
    stream: false, state: 'queued', position: null, queuedAt: 0, startedAt: null, firstByteAt: null, finishedAt: null,
    status: null, error: null, usage: null, bytes: 0, origin: { kind: 'app' }, source: { kind: 'app', label: 'Test caller' },
    ...overrides,
  }
}

function lane(overrides: Partial<ProxyLane> = {}): ProxyLane {
  return { provider: 'openai', label: 'OpenAI', parallel: true, limit: 4, running: 0, queued: 0, enabled: true, ...overrides }
}

function agent(overrides: Partial<AgentSessionWork> = {}): AgentSessionWork {
  return { sessionId: 'video-scratch:mira', profileId: 'video-scratch', profileName: 'Bit', subjectLabel: 'Mira', href: '/video/scratch/mira', turn: null, queued: [], ...overrides }
}

function emptyQueue(overrides: Partial<WorkQueue> = {}): WorkQueue {
  return { at: 0, proxy: { ok: false, error: 'down' }, agents: [], images: [], ...overrides }
}

test('queueCounts tallies running and waiting across proxy requests, agent work and image runs', () => {
  const data = emptyQueue({
    proxy: {
      ok: true,
      lanes: [],
      sessions: [],
      requests: [request({ id: 'a', state: 'running' }), request({ id: 'b', state: 'queued' }), request({ id: 'c', state: 'done' })],
      runs: [{ id: 'r1', agent: 'bot', sessionId: 's', model: 'x', state: 'running', activity: null, startedAt: 0, finishedAt: null, error: null }],
    },
    agents: [agent({ turn: { id: 't', phase: 'working', running: true, startedAt: 0, finishedAt: null, activity: null, model: 'x', error: null }, queued: [{ messageId: 'm1', text: 'hi', createdAt: 0 }] })],
    images: [{ job: { id: 'j1', ownerId: 'o1', outputId: 'out', kind: 'generate', phase: 'running', running: true, stage: 'Sampling', progress: null, startedAt: 0, finishedAt: null, error: null }, ownerKind: 'hero', label: 'Mira', href: '/x' } satisfies ImageRunWork],
  })
  // running: 1 streaming request-state request + 1 proxy run + 1 agent turn + 1 image run = 4; waiting: 1 queued request + 1 queued message = 2
  assertEquals(queueCounts(data), { running: 4, waiting: 2 })
  assertEquals(queueBadgeCount(data), 6)
  assertEquals(queueSummaryText(queueCounts(data)), '4 running · 2 waiting')
})

test('queueCounts ignores proxy data when the proxy is unreachable, but still counts agents and images', () => {
  const data = emptyQueue({
    agents: [agent({ turn: { id: 't', phase: 'thinking', running: true, startedAt: 0, finishedAt: null, activity: null, model: 'x', error: null }, queued: [] })],
  })
  assertEquals(queueCounts(data), { running: 1, waiting: 0 })
  assertEquals(queueSummaryText({ running: 0, waiting: 0 }), 'Idle')
})

test('visibleRequests: active filter hides finished states; all filter keeps active and caps finished', () => {
  const requests = [request({ id: 'a', state: 'running' }), request({ id: 'b', state: 'done' }), request({ id: 'c', state: 'failed' })]
  assertEquals(visibleRequests(requests, 'active', TEST_POLICIES.ui.queue.finishedRequests).map((r) => r.id), ['a'])
  assertEquals(visibleRequests(requests, 'all', 1).map((r) => r.id), ['a', 'b'])
  assertEquals(visibleRequests(requests, 'all', 100).map((r) => r.id), ['a', 'b', 'c'])
})

test('requestStateLabel shows a queued request\'s place in line instead of the word "Queued"', () => {
  assertEquals(requestStateLabel({ state: 'queued', position: 2 }), '#2 in line')
  assertEquals(requestStateLabel({ state: 'queued', position: null }), 'Queued')
  assertEquals(requestStateLabel({ state: 'running', position: null }), 'Running')
  assertEquals(requestStateLabel({ state: 'dropped', position: null }), 'Dropped')
})

test('requestSessionLabel prefers the agent origin, then the session label, then null', () => {
  const sessions: ProxySession[] = [{ id: 's1', label: 'Hero designer: Mira', meta: {}, turnId: null, createdAt: 0, lastActivityAt: 0, closed: false }]
  assertEquals(requestSessionLabel(request({ origin: { kind: 'agent', runId: 'r', agent: 'planner' } }), sessions), 'proxy agent: planner')
  assertEquals(requestSessionLabel(request({ sessionId: 's1' }), sessions), 'Hero designer: Mira')
  assertEquals(requestSessionLabel(request({ sessionId: 'missing' }), sessions), null)
  assertEquals(requestSessionLabel(request({ sessionId: null }), sessions), null)
})

test('groupRequestsByLane orders groups like the lanes strip and appends unknown providers', () => {
  const lanes = [lane({ provider: 'custom-local' }), lane({ provider: 'openai' })]
  const requests = [request({ id: 'a', provider: 'openai' }), request({ id: 'b', provider: 'custom-local' }), request({ id: 'c', provider: 'venice' })]
  const groups = groupRequestsByLane(requests, lanes)
  assertEquals(groups.map((g) => g.provider), ['custom-local', 'openai', 'venice'])
  assertEquals(groups[0]!.requests.map((r) => r.id), ['b'])
})

test('unassignedRequests drops requests whose session belongs to a shown agent card', () => {
  const requests = [request({ id: 'a', sessionId: 'video-scratch:mira' }), request({ id: 'b', sessionId: null }), request({ id: 'c', sessionId: 'other' })]
  const ids = agentSessionIds([agent()])
  assertEquals(unassignedRequests(requests, ids).map((r) => r.id), ['b', 'c'])
})

test('laneModeLabel distinguishes parallel, one-at-a-time, and per-model lanes', () => {
  assertEquals(laneModeLabel(lane({ parallel: true, limit: 4 })), 'parallel · up to 4')
  assertEquals(laneModeLabel(lane({ parallel: false, limit: 1 })), 'one at a time')
  assertEquals(laneModeLabel(lane({ modelConcurrency: true, poolSize: 1 })), 'per model · 1 box')
  assertEquals(laneModeLabel(lane({ modelConcurrency: true, poolSize: 3 })), 'per model · 3 boxes')
  assertEquals(laneModeLabel(lane({ modelConcurrency: true, poolSize: null })), 'per model')
  assertEquals(laneModeLabel(lane({ modelConcurrency: true })), 'per model')
})

test('isAgentActive / visibleAgents: a running turn or a queued message counts as active', () => {
  const running = agent({ turn: { id: 't', phase: 'working', running: true, startedAt: 0, finishedAt: null, activity: null, model: 'x', error: null } })
  const waiting = agent({ sessionId: 'other', turn: null, queued: [{ messageId: 'm', text: 'hi', createdAt: 0 }] })
  const idle = agent({ sessionId: 'idle', turn: { id: 't', phase: 'complete', running: false, startedAt: 0, finishedAt: 1, activity: null, model: 'x', error: null } })
  assert(isAgentActive(running) && isAgentActive(waiting) && !isAgentActive(idle))
  assertEquals(visibleAgents([running, waiting, idle], 'active').map((a) => a.sessionId), [running.sessionId, 'other'])
  assertEquals(visibleAgents([running, waiting, idle], 'all').length, 3)
})

test('turnActivityLabel falls back to a phase-appropriate placeholder when there is no live activity', () => {
  assertEquals(turnActivityLabel({ id: 't', phase: 'thinking', running: true, startedAt: 0, finishedAt: null, activity: null, model: 'x', error: null }), 'Thinking…')
  assertEquals(turnActivityLabel({ id: 't', phase: 'working', running: true, startedAt: 0, finishedAt: null, activity: 'Generating image', model: 'x', error: null }), 'Generating image')
})

test('visibleImages: all filter sorts finished runs most-recent-first and caps them', () => {
  const images: ImageRunWork[] = [
    { job: { id: 'a', ownerId: 'o', outputId: 'x', kind: 'generate', phase: 'complete', running: false, stage: 'Done', progress: null, startedAt: 0, finishedAt: 10, error: null }, ownerKind: 'hero', label: 'A', href: '/a' },
    { job: { id: 'b', ownerId: 'o', outputId: 'x', kind: 'generate', phase: 'running', running: true, stage: 'Sampling', progress: null, startedAt: 0, finishedAt: null, error: null }, ownerKind: 'hero', label: 'B', href: '/b' },
    { job: { id: 'c', ownerId: 'o', outputId: 'x', kind: 'generate', phase: 'complete', running: false, stage: 'Done', progress: null, startedAt: 0, finishedAt: 20, error: null }, ownerKind: 'hero', label: 'C', href: '/c' },
  ]
  assertEquals(visibleImages(images, 'active', TEST_POLICIES.ui.queue.finishedImages).map((i) => i.job.id), ['b'])
  assertEquals(visibleImages(images, 'all', TEST_POLICIES.ui.queue.finishedImages).map((i) => i.job.id), ['b', 'c', 'a'])
  assertEquals(visibleImages(images, 'all', 1).map((i) => i.job.id), ['b', 'c'])
})

test('visibleRuns: the active filter hides finished proxy agent runs', () => {
  const run = (id: string, state: ProxyAgentRun['state']): ProxyAgentRun => ({ id, agent: 'research', sessionId: 's', model: 'p/m', state, activity: null, startedAt: 0, finishedAt: state === 'running' ? null : 1, error: null })
  const runs = [run('a', 'running'), run('b', 'done'), run('c', 'failed')]
  assertEquals(visibleRuns(runs, 'active').map((item) => item.id), ['a'])
  assertEquals(visibleRuns(runs, 'all').map((item) => item.id), ['a', 'b', 'c'])
})

test('actionsEqual / isPendingAction match same-kind actions only when their ids line up', () => {
  assert(actionsEqual({ kind: 'cancel-request', requestId: 'r1' }, { kind: 'cancel-request', requestId: 'r1' }))
  assert(!actionsEqual({ kind: 'cancel-request', requestId: 'r1' }, { kind: 'cancel-request', requestId: 'r2' }))
  assert(!actionsEqual({ kind: 'cancel-request', requestId: 'r1' }, { kind: 'remove-request', requestId: 'r1' }))
  assert(actionsEqual({ kind: 'flush' }, { kind: 'flush' }))
  assert(!actionsEqual({ kind: 'flush', provider: 'openai' }, { kind: 'flush' }))
  assert(isPendingAction({ kind: 'clear-finished' }, { kind: 'clear-finished' }))
  assert(!isPendingAction(null, { kind: 'clear-finished' }))
})

test('jobLaneLabel names kinds of work and workerLabel the engine containers', () => {
  assertEquals(jobLaneLabel('comfyui'), 'Pictures')
  assertEquals(jobLaneLabel('comfyui-video'), 'Video')
  assertEquals(jobLaneLabel('media'), 'Media')
  assertEquals(workerLabel('comfyui'), 'Image engine')
  assertEquals(workerLabel('comfyui-video'), 'Video engine')
})

test('workerDoing is off when down, else video, picture or idle by what it runs', () => {
  assertEquals(workerDoing({ worker: 'comfyui-video', up: false, video: true, running: null }), 'off')
  assertEquals(workerDoing({ worker: 'comfyui-video', up: true, video: true, running: 'comfyui-video' }), 'video')
  assertEquals(workerDoing({ worker: 'comfyui', up: true, video: false, running: 'comfyui' }), 'picture')
  assertEquals(workerDoing({ worker: 'comfyui', up: true, video: false, running: null }), 'idle')
})
