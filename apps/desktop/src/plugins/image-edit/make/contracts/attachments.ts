import * as v from 'valibot'
import type { AgentAttachmentContract } from '~/lib/agents/attachments'
import type { AgentAttachment } from '~/lib/agents/types'

const schema = v.strictObject({ kind: v.literal('scratch-image'), sessionId: v.pipe(v.string(), v.uuid()), imageId: v.pipe(v.string(), v.uuid()) })
export type ScratchImageAttachment = v.InferOutput<typeof schema>
export const parseScratchImageAttachment = (value: unknown): ScratchImageAttachment => v.parse(schema, value)
const payload = (value: AgentAttachment) => parseScratchImageAttachment({ kind: value.kind, sessionId: value.sessionId, imageId: value.imageId })
export function scratchImageAttachmentKey(value: AgentAttachment) { const item = payload(value); return `${item.kind}:${item.sessionId}:${item.imageId}` }
export const scratchImageAttachmentContract: AgentAttachmentContract = {
  kind: 'scratch-image', parse: parseScratchImageAttachment, payload, key: scratchImageAttachmentKey,
  picture: (value) => { const item = payload(value); return { source: 'scratch-image', ref: `${item.sessionId}/${item.imageId}` } },
}
