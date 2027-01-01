import type { LaneInfo, MiddlewarePlugin } from '../../../contracts/plugins.ts'
import { PLUGIN_CONTRACT_VERSION } from '../../../contracts/plugins.ts'

/**
 * Adaptive concurrency headroom for parallel cloud lanes (gradient-style, as
 * in Netflix's concurrency-limits Gradient2): each successful attempt's
 * latency is compared with a slow moving average; when latency rises above
 * the tolerated ratio the limit shrinks proportionally, otherwise it grows by
 * about √limit. A 429 halves it. The effective limit stays within
 * [1, configured capacity]. Serial and local lanes are never narrowed.
 */

const TOLERANCE = 1.5
const LONG_WEIGHT = 0.05
const SMOOTHING = 0.2

type State = { limit: number; longRtt: number | null }

export type HeadroomPlugin = MiddlewarePlugin & { current(laneId: string): number | null }

export function createHeadroomMiddleware(): HeadroomPlugin {
  const lanes = new Map<string, State>()
  function state(lane: LaneInfo): State {
    let entry = lanes.get(lane.id)
    if (!entry) { entry = { limit: lane.capacity, longRtt: null }; lanes.set(lane.id, entry) }
    entry.limit = Math.min(Math.max(entry.limit, 1), lane.capacity)
    return entry
  }
  return {
    contractVersion: PLUGIN_CONTRACT_VERSION,
    id: 'headroom',
    version: '1.0.0',
    kind: 'middleware',
    capabilities: { scope: 'requests' },
    current(laneId) {
      const entry = lanes.get(laneId)
      return entry ? Math.max(1, Math.floor(entry.limit)) : null
    },
    hooks: {
      limit(lane, current) {
        if (!lane.adaptive) return current
        return Math.min(current, Math.max(1, Math.floor(state(lane).limit)))
      },
      onSettle(lane, outcome) {
        if (!lane.adaptive) return
        const entry = state(lane)
        if (outcome.status === 429) { entry.limit = Math.max(1, entry.limit / 2); return }
        if (!outcome.final || !outcome.ok || outcome.latencyMs === null) return
        const rtt = Math.max(1, outcome.latencyMs)
        entry.longRtt = entry.longRtt === null ? rtt : entry.longRtt * (1 - LONG_WEIGHT) + rtt * LONG_WEIGHT
        const gradient = Math.min(1, Math.max(0.5, (entry.longRtt * TOLERANCE) / rtt))
        const target = entry.limit * gradient + Math.sqrt(entry.limit)
        entry.limit = Math.min(lane.capacity, Math.max(1, entry.limit * (1 - SMOOTHING) + target * SMOOTHING))
      },
    },
  }
}
