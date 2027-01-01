import { test } from 'bun:test'
import { applyAgentLive } from '../../src/lib/agents/live.ts'
import type { HubEvent } from '../../src/lib/events/contract.ts'

/** Agent live states follow events: running turns and their images are patched, idle sessions refetch. */
function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

const event = (topic: HubEvent['topic'], payload: unknown) => ({ scope: 'workspace:w1', topic, seq: 1, at: 0, payload }) as HubEvent
const turn = (running: boolean) => ({ id: 't', phase: running ? 'working' : 'complete', running, startedAt: 1, finishedAt: running ? null : 2, response: '', reasoning: '', activity: [], error: null, model: 'm', contextTokens: 0 })
const busy = { turn: turn(true), queued: [], job: null }

test('a running turn and its image run patch the live state', () => {
  const next = applyAgentLive!(busy, event('agent.turn', { sessionId: 'image-scratchpad:s1', turn: { ...turn(true), response: 'Hi' }, queued: [] })) as { turn: { response: string } }
  assert(next.turn.response === 'Hi')
  const ran = applyAgentLive!(busy, event('image.run', { ownerId: 's1', stage: 'Sampling' })) as { job: { stage: string } }
  assert(ran.job.stage === 'Sampling')
  assert(applyAgentLive!(null, event('image.run', { ownerId: 's1', stage: 'Sampling' })) === null, 'an idle session stays idle on a user-started run')
})

test('a turn going idle, or one not cached as busy, is refetched rather than guessed', () => {
  assert(applyAgentLive!(busy, event('agent.turn', { sessionId: 'image-scratchpad:s1', turn: turn(false), queued: [] })) === undefined)
  assert(applyAgentLive!(null, event('agent.turn', { sessionId: 'image-scratchpad:s1', turn: turn(true), queued: [] })) === undefined)
})
