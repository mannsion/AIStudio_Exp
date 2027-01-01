import type { LaneInfo, MiddlewarePlugin } from '../../../contracts/plugins.ts'
import { PLUGIN_CONTRACT_VERSION } from '../../../contracts/plugins.ts'

/**
 * Adaptive backoff after a 429 (or a 503 with Retry-After). A throttled
 * attempt pauses the whole lane for the upstream's Retry-After when it sent
 * one, otherwise for an exponential backoff (1 s doubling to 60 s) that resets
 * on the next success. Memory only.
 */

const BACKOFF_START_MS = 1_000
const BACKOFF_MAX_MS = 60_000

type State = { pausedUntil: number; backoffMs: number }

export type BackoffPlugin = MiddlewarePlugin & { pausedUntil(laneId: string): number | null }

export function createBackoffMiddleware(): BackoffPlugin {
  const lanes = new Map<string, State>()
  function state(lane: LaneInfo): State {
    let entry = lanes.get(lane.id)
    if (!entry) { entry = { pausedUntil: 0, backoffMs: BACKOFF_START_MS }; lanes.set(lane.id, entry) }
    return entry
  }
  return {
    contractVersion: PLUGIN_CONTRACT_VERSION,
    id: 'backoff',
    version: '1.0.0',
    kind: 'middleware',
    capabilities: { scope: 'both' },
    pausedUntil(laneId) {
      const until = lanes.get(laneId)?.pausedUntil ?? 0
      return until > 0 ? until : null
    },
    hooks: {
      delay(lane, now) {
        return Math.max(0, state(lane).pausedUntil - now)
      },
      onSettle(lane, outcome, now) {
        const entry = state(lane)
        if (outcome.status === 429 || (outcome.status === 503 && outcome.retryAfterMs !== null)) {
          const wait = outcome.retryAfterMs ?? entry.backoffMs
          entry.backoffMs = Math.min(entry.backoffMs * 2, BACKOFF_MAX_MS)
          entry.pausedUntil = Math.max(entry.pausedUntil, now + wait)
        } else if (outcome.final && outcome.ok) {
          entry.backoffMs = BACKOFF_START_MS
        }
      },
    },
  }
}
