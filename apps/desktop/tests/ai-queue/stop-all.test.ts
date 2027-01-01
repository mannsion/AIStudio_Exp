import { test } from 'bun:test'
import { stopAllCount, stopAllPlan } from '../../src/lib/ai-queue/stop-all.ts'
import type { AgentSessionWork, ImageRunWork, WorkQueue } from '../../src/lib/ai-queue/types.ts'
import type { ProxyRequest } from '../../../../infrastructure/conductor/server/types.ts'

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}
const same = (got: unknown, want: unknown, what: string) => assert(JSON.stringify(got) === JSON.stringify(want), `${what}: got ${JSON.stringify(got)}, wanted ${JSON.stringify(want)}`)

const request = (id: string, state: ProxyRequest['state']) => ({ id, state }) as ProxyRequest
const turn = (running: boolean): NonNullable<AgentSessionWork['turn']> => ({ id: 't', phase: running ? 'working' : 'complete', running, startedAt: 0, finishedAt: running ? null : 1, activity: null, model: 'x', error: null })
const agent = (sessionId: string, over: Partial<AgentSessionWork> = {}): AgentSessionWork => ({ sessionId, profileId: 'video-scripts', profileName: 'Bit', subjectLabel: 'A script', href: '/video/scripts/a', turn: null, queued: [], ...over })
const run = (ownerId: string, running: boolean): ImageRunWork => ({ job: { ownerId, running } as ImageRunWork['job'], ownerKind: 'video-scripts-session', label: 'A script', href: '/video/scripts/a' })
const queue = (over: Partial<WorkQueue> = {}): WorkQueue => ({ at: 0, proxy: { ok: true, lanes: [], sessions: [], requests: [], runs: [] }, engine: { ok: true, lanes: [], workers: [], jobs: [], gpus: {} }, agents: [], images: [], ...over })
const job = (id: string, state: string) => ({ id, state }) as Extract<WorkQueue['engine'], { ok: true }>['jobs'][number]

test('Stop everything takes every agent that works or waits, every run under way, every open job and request', () => {
  const plan = stopAllPlan(queue({
    agents: [agent('a:1', { turn: turn(true) }), agent('a:2', { queued: [{ messageId: 'm', text: 'next', createdAt: 0 }] }), agent('a:3', { turn: turn(false) })],
    images: [run('take-1', true), run('take-2', false)],
    engine: { ok: true, lanes: [], workers: [], jobs: [job('j1', 'running'), job('j2', 'queued'), job('j3', 'done'), job('j4', 'cancelled')], gpus: {} },
    proxy: { ok: true, lanes: [], sessions: [], runs: [], requests: [request('r1', 'queued'), request('r2', 'streaming'), request('r3', 'running'), request('r4', 'done'), request('r5', 'failed')] },
  }))
  same(plan.agents, ['a:1', 'a:2'], 'agents')
  same(plan.images, [{ ownerKind: 'video-scripts-session', ownerId: 'take-1' }], 'runs')
  same(plan.jobs, ['j1', 'j2'], 'jobs')
  same(plan.requests, ['r1', 'r2', 'r3'], 'requests')
  // two agents, the larger of one run and two jobs, three requests
  same(stopAllCount(plan), 7, 'count')
})

test('Stop everything has nothing to stop on an idle queue, and reads no proxy or engine that is unreachable', () => {
  same(stopAllCount(stopAllPlan(queue())), 0, 'idle')
  const down = stopAllPlan(queue({ proxy: { ok: false, error: 'down' }, engine: { ok: false, error: 'down' }, agents: [agent('a:1', { turn: turn(true) })] }))
  same(down, { agents: ['a:1'], images: [], jobs: [], requests: [] }, 'unreachable proxy and engine')
})
