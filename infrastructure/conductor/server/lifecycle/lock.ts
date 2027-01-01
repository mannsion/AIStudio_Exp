import type { ConfigStore } from '../config.ts'
import type { AgentHost, Queue } from '../queue.ts'

/** Seal the configured runtime while retaining the bootstrap/control service itself. */
export function lockConfiguredRuntime(config: ConfigStore, queue: Queue, agents?: AgentHost): void {
  config.clear()
  queue.resetMeta()
  for (const session of new Set(agents?.list().map((run) => run.sessionId) ?? [])) agents?.cancelSession(session)
  for (const request of queue.snapshot([]).requests) queue.cancelRequest(request.id)
  queue.flush({})
  queue.clear()
}
