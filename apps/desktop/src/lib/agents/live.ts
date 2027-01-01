import { applying } from '../query-scope'
import type { AgentLiveState } from './api'
import type { AgentTurn } from './types'

/**
 * Keeps an agent session's live state current from events: a running turn's `agent.turn` replaces its turn
 * and queue, and an `image.run` of the subject replaces the image it is making. A session going idle, or one
 * not yet cached as busy, refetches instead: only the server knows when the outcome is saved.
 */
export const applyAgentLive = applying<AgentLiveState>((data, event) => {
  if (event.topic === 'agent.turn') {
    const { turn, queued } = event.payload
    if (!data || !(turn?.running || queued.length)) return undefined
    return { ...data, turn: turn as AgentTurn | null, queued: queued.map(({ messageId, text, createdAt }) => ({ messageId, text, createdAt })) }
  }
  if (event.topic === 'image.run') return data && { ...data, job: event.payload }
  return undefined
})
