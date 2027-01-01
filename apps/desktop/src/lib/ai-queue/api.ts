import { resources } from '../events/resources'
import { applyWorkQueue } from './live'
import { queryOptions } from '@tanstack/react-query'
import { createServerFn } from '@tanstack/react-start'
import * as v from 'valibot'
import type { WorkQueue } from './types'
import type { AppPolicies } from '../policies/schema'

/** The AI queue window's data and actions (src/server/ai-queue/work-queue.ts). */
export type QueueAction =
  /** Stop an agent session's running turn and drop the messages waiting behind it. */
  | { kind: 'stop-agent'; sessionId: string }
  /** Take one waiting message out of an agent session's queue (it shows as "Didn't run"). */
  | { kind: 'cancel-queued'; sessionId: string; messageId: string }
  /** Cancel one model request in the proxy (queued or running). */
  | { kind: 'cancel-request'; requestId: string }
  /** Forget a finished model request. */
  | { kind: 'remove-request'; requestId: string }
  /** Cancel every active model request and proxy agent run of a session. */
  | { kind: 'cancel-proxy-session'; sessionId: string }
  /** Drop every queued (not yet running) model request, of one provider or all. */
  | { kind: 'flush'; provider?: string }
  /** Forget finished requests, agent runs and idle sessions. */
  | { kind: 'clear-finished' }
  /** Stop a ComfyUI image run. */
  | { kind: 'cancel-image'; ownerKind: string; ownerId: string }
  /** Cancel one Conductor engine job (ComfyUI lane), queued or running. */
  | { kind: 'cancel-job'; jobId: string }
  /** Stop everything of the open workspace: every agent, every run, every engine job and every model request (lib/ai-queue/stop-all.ts). */
  | { kind: 'stop-all' }

const actionSchema = (policies: AppPolicies) => {
const text = v.pipe(v.string(), v.minLength(1), v.maxLength(policies.validation.identifierChars))
return v.variant('kind', [
  v.strictObject({ kind: v.literal('stop-agent'), sessionId: text }),
  v.strictObject({ kind: v.literal('cancel-queued'), sessionId: text, messageId: text }),
  v.strictObject({ kind: v.literal('cancel-request'), requestId: text }),
  v.strictObject({ kind: v.literal('remove-request'), requestId: text }),
  v.strictObject({ kind: v.literal('cancel-proxy-session'), sessionId: text }),
  v.strictObject({ kind: v.literal('flush'), provider: v.optional(text) }),
  v.strictObject({ kind: v.literal('clear-finished') }),
  v.strictObject({ kind: v.literal('cancel-image'), ownerKind: text, ownerId: v.pipe(v.string(), v.uuid()) }),
  v.strictObject({ kind: v.literal('cancel-job'), jobId: text }),
  v.strictObject({ kind: v.literal('stop-all') }),
])
}

export const getWorkQueue = createServerFn({ method: 'GET' }).handler(async (): Promise<WorkQueue> => {
  const { workQueue } = await import('~/server/ai-queue/work-queue')
  // A read never publishes: queue changes come from Conductor's own events (a read that published would loop).
  return await workQueue()
})

export const runQueueAction = createServerFn({ method: 'POST' })
  .validator(async (value: QueueAction) => {
    const { readPolicies } = await import('~/server/policies/store')
    return v.parse(actionSchema(await readPolicies()), value) as QueueAction
  })
  .handler(async ({ data }) => {
    const { queueAction } = await import('~/server/ai-queue/work-queue')
    await queueAction(data)
    return { ok: true as const }
  })

/**
 * Kept current by events, never polled: Conductor's job lanes (`queue.changed`), model requests (`proxy.changed`),
 * agent turns (`agent.turn`) and the app's image runs (`image.run`); progress is applied in place (live.ts).
 */
export const workQueueQuery = queryOptions({
  queryKey: ['work-queue'],
  queryFn: () => getWorkQueue(),
  meta: { reads: [resources.jobs, resources.requests, resources.agent(''), resources.run('')], apply: applyWorkQueue },
})
