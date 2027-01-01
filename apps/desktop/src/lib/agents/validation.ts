import * as v from 'valibot'
import { list, text, positiveInteger } from '../validation/bounds'
import type { AppPolicies } from '../policies/schema'
import { agentAttachmentEnvelopeSchema } from './attachments'
import { parseAgentAttachment, parseStoredAgentAttachment } from '../../plugins/registry/attachments'
import type { AgentAttachment } from './types'

/** Schemas for the conversation parts every agent document stores (see ./types.ts). */
export const agentIdSchema = v.pipe(v.string(), v.uuid())
const timestamp = v.pipe(v.number(), v.finite(), v.minValue(0))

export const agentAttachmentSchema = v.pipe(agentAttachmentEnvelopeSchema, v.transform((value: AgentAttachment) => parseAgentAttachment(value)))
const storedAgentAttachmentSchema = v.pipe(agentAttachmentEnvelopeSchema, v.transform((value: AgentAttachment) => parseStoredAgentAttachment(value)))
export function createAgentValidation(policies: AppPolicies | null) {
const limits = policies?.validation
const longText = text(limits?.longTextChars)
const agentAttachmentsSchema = list(policies ? agentAttachmentSchema : storedAgentAttachmentSchema, policies?.agents.attachments)

/**
 * What an activity is about: an id, or a place an agent's `show` asks its page to open (`show:<kind>:<id>`, Scripts' dock reads it back and follow it).
 */
const activityTargetSchema = v.union([agentIdSchema, v.pipe(v.string(), v.maxLength(200), v.regex(/^show:[a-z]+:[A-Za-z0-9_-]+$/))])

/** The picture an activity shows: an image id, or one picture of a feature's own record (`<kind>/<id>/<name>`). */
const activityImageSchema = v.union([agentIdSchema, v.pipe(v.string(), v.maxLength(200), v.regex(/^[a-z]+\/[0-9a-f-]{36}\/[a-z0-9_]+$/))])

/** Records written before the agents were shared named the image `stepId` and the saved hero `heroId`. */
const agentActivitySchema = v.pipe(
  v.strictObject({
    id: agentIdSchema,
    kind: v.pipe(text(policies?.agents.activityKindChars), v.regex(/^[a-z][a-z-]*$/)),
    label: text(limits?.activityLabelChars),
    status: v.picklist(['running', 'done', 'failed', 'cancelled']),
    detail: v.nullable(text(limits?.errorChars)),
    imageId: v.optional(v.nullable(activityImageSchema)),
    targetId: v.optional(v.nullable(activityTargetSchema)),
    stepId: v.optional(v.nullable(agentIdSchema)),
    heroId: v.optional(v.nullable(agentIdSchema)),
    made: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
    link: v.optional(v.nullable(v.pipe(text(limits?.pathChars), v.regex(/^(civitai|hf)(\/|\?|$)/)))),
    agent: v.optional(v.pipe(text(limits?.identifierChars), v.regex(/^[a-z][a-z-]*$/))),
    progress: v.optional(v.nullable(v.strictObject({ done: v.pipe(v.number(), v.minValue(0)), total: v.nullable(v.pipe(v.number(), v.minValue(0))) }))),
    loop: v.optional(v.strictObject({ index: v.pipe(v.number(), v.integer(), v.minValue(1)), count: v.nullable(v.pipe(v.number(), v.integer(), v.minValue(1))) })),
    attempt: v.optional(v.strictObject({ index: v.pipe(v.number(), v.integer(), v.minValue(1)), best: v.nullable(v.number()), target: v.number() })),
    at: timestamp,
  }),
  v.transform(({ stepId, heroId, imageId, targetId, ...rest }) => ({ ...rest, imageId: imageId ?? stepId ?? null, targetId: targetId ?? heroId ?? null })),
)

const traceText = text(policies?.agents.traceChars)
const subagent = { agent: v.optional(text(limits?.identifierChars)), task: v.optional(text(limits?.pathChars)) }
/** A tool call the model was still writing when the log was taken (a turn stopped mid-call); never more than a few. */
const toolDraftSchema = v.strictObject({
  name: v.pipe(v.string(), v.maxLength(limits?.identifierChars ?? 200)), characters: v.pipe(v.number(), v.integer(), v.minValue(0)),
  items: v.pipe(v.record(v.pipe(v.string(), v.maxLength(limits?.pathChars ?? 1000)), v.pipe(v.number(), v.integer(), v.minValue(0))), v.check((items) => Object.keys(items).length <= 64)),
  last: v.nullable(v.strictObject({ key: v.pipe(v.string(), v.maxLength(limits?.identifierChars ?? 200)), text: v.pipe(v.string(), v.maxLength(400)) })),
  done: v.boolean(),
})
const agentTraceEntrySchema = v.variant('kind', [
  v.strictObject({
    kind: v.literal('model'), id: text(limits?.pathChars), at: timestamp, reasoningAt: v.pipe(v.number(), v.integer(), v.minValue(0)), text: traceText,
    reasoning: v.optional(text(policies ? policies.agents.traceChars * 4 : undefined)), answeringAt: v.optional(timestamp), drafts: v.optional(v.pipe(v.array(toolDraftSchema), v.maxLength(16))), live: v.optional(v.strictObject({ at: timestamp, text: text(400) })), ...subagent,
  }),
  v.strictObject({
    kind: v.literal('tool'), id: text(limits?.pathChars), at: timestamp, name: text(limits?.identifierChars), input: traceText, output: v.nullable(traceText),
    error: v.boolean(), images: v.pipe(v.number(), v.integer(), v.minValue(0)), finishedAt: v.nullable(timestamp), ...subagent,
  }),
  v.strictObject({ kind: v.literal('steer'), id: text(limits?.pathChars), at: timestamp, text: traceText, delivered: v.boolean(), ...subagent }),
  v.strictObject({
    kind: v.literal('task'), id: text(limits?.pathChars), at: timestamp, text: traceText, status: v.picklist(['running', 'done', 'failed', 'cancelled']),
    report: v.nullable(traceText), finishedAt: v.nullable(timestamp), ...subagent,
  }),
  v.strictObject({
    kind: v.literal('ask'), id: text(limits?.pathChars), at: timestamp, label: text(limits?.labelChars), text: traceText,
    reasoning: text(policies ? policies.agents.traceChars * 4 : undefined), error: v.boolean(), finishedAt: v.nullable(timestamp),
    parent: v.optional(text(limits?.pathChars)), ...subagent,
  }),
])

const agentTurnRecordSchema = v.strictObject({
  phase: v.picklist(['complete', 'cancelled', 'error']),
  activity: list(agentActivitySchema, policies?.agents.activityEntries),
  model: text(limits?.modelChars),
  startedAt: timestamp,
  finishedAt: timestamp,
  contextTokens: v.pipe(v.number(), v.integer(), v.minValue(0)),
  reasoning: v.optional(text(policies?.agents.reasoningSavedChars)),
  reasoningAt: v.optional(v.pipe(v.number(), v.integer(), v.minValue(0))),
  trace: v.optional(list(agentTraceEntrySchema, policies?.agents.traceEntries)),
})

/** A sender's id from whatever was saved: lower case, runs of other characters as one dash ("Drive finished" → "drive-finished"). */
function senderId(value: string): string {
  return value.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64)
}

const agentMessageSchema = v.strictObject({
  id: agentIdSchema, role: v.picklist(['user', 'assistant']), content: longText,
  createdAt: timestamp, runId: v.optional(agentIdSchema),
  status: v.optional(v.picklist(['queued', 'pending', 'done', 'failed'])),
  error: v.optional(v.nullable(text(limits?.errorChars))),
  turn: v.optional(agentTurnRecordSchema),
  attachments: v.optional(agentAttachmentsSchema),
  // who a request is from when it is not the user: an agent profile's id, or a sender's own id (`make-it`, `drive`). A label saved by an
  // older build ("Drive finished") is read as its id, so one bad value never hides a whole conversation.
  from: v.optional(v.pipe(v.string(), v.transform(senderId), v.regex(/^[a-z][a-z0-9-]{0,63}$/))),
})

/** Added after the first hero files; documents without it read as an empty memory. */
const agentMemorySchema = v.optional(v.strictObject({
  summary: text(limits?.summaryChars),
  through: v.nullable(agentIdSchema),
  compactedAt: v.nullable(timestamp),
}), { summary: '', through: null, compactedAt: null })

/** What the user may send in one request. */
const agentRequestText = v.pipe(text(limits?.longTextChars), v.trim(), v.minLength(1))
return { agentAttachmentsSchema, agentActivitySchema, agentTurnRecordSchema, agentMessageSchema, agentMemorySchema, agentRequestText }
}
