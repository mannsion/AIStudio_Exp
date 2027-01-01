import type { AgentSessionView, AgentTurnOutcome } from '../../../../../infrastructure/conductor/contracts/agents'
import type { AgentMessage } from './types'

/**
 * Requests the conversation still shows as waiting or running while Conductor has no turn for them: the app and
 * Conductor lost contact while the turn ran (its outcome never reached the app), or Conductor restarted. They are settled
 * by one deterministic rule, so a conversation never keeps a request that looks underway while nothing runs it.
 */

/** How the conversation explains a request whose turn was lost. */
export const LOST_TURN_REASON = "The agent's turn was lost: AIStudio and Conductor lost contact while it ran. Nothing it had started was undone."

/**
 * A request younger than this, or a turn Conductor finished less than this ago, is left alone: the request may still be
 * on its way to Conductor, and a finished turn's outcome may still be on its way to the app.
 */
export const LOST_TURN_GRACE_MS = 10_000

export type LostRequest =
  /** Conductor has no turn for it: it fails with {@link LOST_TURN_REASON}. */
  | { kind: 'lost'; messageId: string; turnId: string | null }
  /** Conductor's session view still holds the finished turn: its outcome is saved as `finish` saves it. */
  | { kind: 'outcome'; messageId: string; turnId: string; outcome: AgentTurnOutcome }

const open = (message: AgentMessage) => message.role === 'user' && (message.status === 'pending' || message.status === 'queued')

/**
 * Which of a conversation's open requests (pending or queued) Conductor no longer runs, given its view of the session
 * (null: none) and the turn each request was submitted as (`turnOf`: the app's live capability, when it still holds one).
 * Left alone: a request younger than `graceMs`, one Conductor lists as queued, the running turn's, a finished turn's
 * Conductor reported less than `graceMs` ago, and a request whose turn is unknown while Conductor runs a turn no request
 * claims (it may be that one, starting).
 */
export function lostRequests(input: {
  messages: readonly AgentMessage[]
  view: Pick<AgentSessionView, 'turn' | 'queued'> | null
  turnOf: (messageId: string) => string | null
  now: number
  graceMs?: number
}): LostRequest[] {
  const grace = input.graceMs ?? LOST_TURN_GRACE_MS
  const turn = input.view?.turn ?? null
  const queued = new Set((input.view?.queued ?? []).flatMap((item) => [item.messageId, item.turnId]))
  const requests = input.messages.filter(open).map((message) => ({ message, turnId: message.runId ?? input.turnOf(message.id) }))
  const unclaimed = Boolean(turn?.running && !requests.some((request) => request.turnId === turn.id))
  const lost: LostRequest[] = []
  for (const { message, turnId } of requests) {
    if (input.now - message.createdAt < grace) continue
    if (queued.has(message.id) || (turnId && queued.has(turnId))) continue
    if (turn && turnId === turn.id) {
      if (turn.running || input.now - (turn.finishedAt ?? input.now) < grace) continue
      lost.push({ kind: 'outcome', messageId: message.id, turnId, outcome: outcomeOf(turn) })
      continue
    }
    if (!turnId && unclaimed) continue
    lost.push({ kind: 'lost', messageId: message.id, turnId })
  }
  return lost
}

/** A finished turn's outcome as Conductor's session view holds it (its activity and log as last shown). */
function outcomeOf(turn: NonNullable<AgentSessionView['turn']>): AgentTurnOutcome {
  const phase = turn.phase === 'complete' ? 'complete' : turn.phase === 'cancelled' ? 'cancelled' : 'error'
  return {
    ran: Boolean(turn.model || turn.trace.length || turn.activity.length),
    phase, response: turn.response, reasoning: turn.reasoning, reasoningAt: turn.reasoningAt,
    activity: structuredClone(turn.activity), trace: structuredClone(turn.trace), model: turn.model,
    startedAt: turn.startedAt, finishedAt: turn.finishedAt ?? turn.startedAt, contextTokens: turn.contextTokens,
    error: phase === 'complete' ? null : turn.error ?? (phase === 'cancelled' ? 'Stopped before the agent finished.' : 'The agent failed.'),
  }
}
