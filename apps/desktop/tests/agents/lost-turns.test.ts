import { test } from 'bun:test'
import { LOST_TURN_GRACE_MS, lostRequests } from '../../src/lib/agents/lost-turns.ts'
import type { AgentSessionView, AgentTurnView } from '../../../../infrastructure/conductor/contracts/agents.ts'
import type { AgentMessage } from '../../src/lib/agents/types.ts'

/** Requests a conversation shows as waiting or running while Conductor has no turn for them are settled by one rule. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const NOW = 1_000_000
const old = NOW - LOST_TURN_GRACE_MS - 1
const request = (id: string, patch: Partial<AgentMessage> = {}): AgentMessage => ({ id, role: 'user', content: 'Make the film.', createdAt: old, error: null, status: 'pending', runId: `turn-${id}`, ...patch })
const turn = (id: string, patch: Partial<AgentTurnView> = {}): AgentTurnView => ({
  id, ownerId: 's1', phase: 'complete', running: false, startedAt: old, finishedAt: old, response: 'Done: three shots.', reasoning: '', reasoningAt: 0,
  activity: [{ id: 'a1', kind: 'add-shot', label: 'Added a shot', status: 'done', detail: null, imageId: null, at: old }],
  trace: [], error: null, model: 'custom-local/local-model', contextTokens: 1200, ...patch,
})
const view = (patch: Partial<Pick<AgentSessionView, 'turn' | 'queued'>> = {}) => ({ turn: null, queued: [], ...patch })
const none = () => null

test('a pending request with no turn in Conductor is lost', () => {
  const lost = lostRequests({ messages: [request('m1')], view: null, turnOf: none, now: NOW })
  assert(lost.length === 1 && lost[0].kind === 'lost' && lost[0].messageId === 'm1' && lost[0].turnId === 'turn-m1')
  const idle = lostRequests({ messages: [request('m1')], view: view({ turn: turn('turn-earlier') }), turnOf: none, now: NOW })
  assert(idle.length === 1 && idle[0].kind === 'lost', 'a finished turn of another request does not answer this one')
})

test('a finished turn Conductor still holds is saved as its outcome', () => {
  const [settled] = lostRequests({ messages: [request('m1')], view: view({ turn: turn('turn-m1') }), turnOf: none, now: NOW })
  assert(settled?.kind === 'outcome' && settled.turnId === 'turn-m1')
  assert(settled.outcome.ran && settled.outcome.phase === 'complete' && settled.outcome.response === 'Done: three shots.' && settled.outcome.error === null)
  assert(settled.outcome.activity.length === 1 && settled.outcome.contextTokens === 1200)
  const [failed] = lostRequests({ messages: [request('m1')], view: view({ turn: turn('turn-m1', { phase: 'error', error: 'The model stopped.' }) }), turnOf: none, now: NOW })
  assert(failed?.kind === 'outcome' && failed.outcome.phase === 'error' && failed.outcome.error === 'The model stopped.')
})

test('a queued, running or starting request is left alone', () => {
  const young = request('m1', { createdAt: NOW - 1000 })
  assert(lostRequests({ messages: [young], view: null, turnOf: none, now: NOW }).length === 0, 'a request still on its way to Conductor')
  const queued = request('m2', { status: 'queued', runId: undefined })
  assert(lostRequests({ messages: [queued], view: view({ queued: [{ turnId: 'turn-m2', messageId: 'm2', text: '', createdAt: old }] }), turnOf: none, now: NOW }).length === 0)
  assert(lostRequests({ messages: [request('m1')], view: view({ turn: turn('turn-m1', { running: true, finishedAt: null }) }), turnOf: none, now: NOW }).length === 0)
  const offering = turn('turn-m1', { finishedAt: NOW - 1000 })
  assert(lostRequests({ messages: [request('m1')], view: view({ turn: offering }), turnOf: none, now: NOW }).length === 0, 'an outcome Conductor finished a moment ago may still be on its way')
  // a queued request whose turn this process does not know may be the running turn no request claims yet (being prepared)
  assert(lostRequests({ messages: [queued], view: view({ turn: turn('turn-unknown', { running: true, finishedAt: null }) }), turnOf: none, now: NOW }).length === 0)
  const known = lostRequests({ messages: [queued], view: view({ turn: turn('turn-other', { running: true, finishedAt: null }) }), turnOf: (id) => id === 'm2' ? 'turn-m2' : null, now: NOW })
  assert(known.length === 1 && known[0].kind === 'lost', 'one whose own turn is known and is neither running nor queued is lost')
})

test('settled and assistant messages are never touched', () => {
  const messages = [request('m1', { status: 'done' }), request('m2', { status: 'failed' }), { ...request('m3'), role: 'assistant' as const }]
  assert(lostRequests({ messages, view: null, turnOf: none, now: NOW }).length === 0)
})
