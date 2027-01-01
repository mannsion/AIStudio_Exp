import type { ControlStatus } from '../../../../../infrastructure/conductor/server/control/types'

/** How long a restart is followed before the page is told it is still running (Compose recreates and verifies within it). */
const FOLLOW_MS = 10 * 60_000
const POLL_MS = 1_000

/** Whether a status still runs an operation on any of these services. */
export function startRunning(status: ControlStatus, ids: readonly string[]): boolean {
  return status.operation?.state === 'running' && status.operation.services.some((id) => ids.includes(id))
}

/**
 * Follows a start Conductor accepted until it is over: the last status when it went through, or an error with Conductor's
 * own words when it failed. `poll` reads Conductor's status; `wait` and `now` are injectable for tests.
 */
export async function settledStart(first: ControlStatus, ids: readonly string[], poll: () => Promise<ControlStatus>, options: { wait?: (ms: number) => Promise<void>; now?: () => number; followMs?: number } = {}): Promise<ControlStatus> {
  const wait = options.wait ?? ((ms) => new Promise<void>((resolve) => setTimeout(resolve, ms)))
  const now = options.now ?? Date.now
  const until = now() + (options.followMs ?? FOLLOW_MS)
  let status = first
  while (startRunning(status, ids)) {
    if (now() > until) throw new Error('The restart is still running. Watch the services below; it finishes on its own.')
    await wait(POLL_MS)
    status = await poll()
  }
  if (status.operation?.state === 'failed' && status.operation.services.some((id) => ids.includes(id))) {
    throw new Error(status.operation.error ?? 'The restart failed. Check the service and retry.')
  }
  return status
}
