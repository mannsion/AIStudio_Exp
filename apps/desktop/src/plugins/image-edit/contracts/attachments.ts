import * as v from 'valibot'
import type { AgentAttachmentContract } from '~/lib/agents/attachments'
import type { AgentAttachment } from '~/lib/agents/types'

/** One version of a board's picture, attached to an edit agent request (dragged from a stack, or picked). */
const schema = v.strictObject({ kind: v.literal('edit-image'), boardId: v.pipe(v.string(), v.uuid()), stackId: v.pipe(v.string(), v.uuid()), versionId: v.pipe(v.string(), v.uuid()) })
export type EditImageAttachment = v.InferOutput<typeof schema>
export const parseEditImageAttachment = (value: unknown): EditImageAttachment => v.parse(schema, value)
const payload = (value: AgentAttachment) => parseEditImageAttachment({ kind: value.kind, boardId: value.boardId, stackId: value.stackId, versionId: value.versionId })
export function editImageAttachmentKey(value: AgentAttachment) { const item = payload(value); return `${item.kind}:${item.boardId}:${item.stackId}:${item.versionId}` }
export const editImageAttachmentContract: AgentAttachmentContract = {
  kind: 'edit-image', parse: parseEditImageAttachment, payload, key: editImageAttachmentKey,
  picture: (value) => { const item = payload(value); return { source: 'edit-version', ref: `${item.boardId}/${item.stackId}/${item.versionId}` } },
}

/** One version of a Detail session's main picture, or one of its references, attached to a Detail agent request. */
const detailImageSchema = v.union([
  v.strictObject({ kind: v.literal('detail-image'), sessionId: v.pipe(v.string(), v.uuid()), versionId: v.pipe(v.string(), v.uuid()) }),
  v.strictObject({ kind: v.literal('detail-image'), sessionId: v.pipe(v.string(), v.uuid()), referenceId: v.pipe(v.string(), v.uuid()) }),
])
export type DetailImageAttachment = v.InferOutput<typeof detailImageSchema>
export const parseDetailImageAttachment = (value: unknown): DetailImageAttachment => v.parse(detailImageSchema, value)
// only the fields that are set: a strict object refuses a key it does not know, even an undefined one
const detailPayload = (value: AgentAttachment) => parseDetailImageAttachment({
  kind: value.kind, sessionId: value.sessionId, ...value.versionId !== undefined ? { versionId: value.versionId } : { referenceId: value.referenceId },
})
export function detailImageAttachmentKey(value: AgentAttachment) {
  const item = detailPayload(value)
  return `${item.kind}:${item.sessionId}:${'versionId' in item ? `version:${item.versionId}` : `reference:${item.referenceId}`}`
}
export const detailImageAttachmentContract: AgentAttachmentContract = {
  kind: 'detail-image', parse: parseDetailImageAttachment, payload: detailPayload, key: detailImageAttachmentKey,
  picture: (value) => {
    const item = detailPayload(value)
    return 'versionId' in item ? { source: 'detail-version', ref: `${item.sessionId}/${item.versionId}` } : { source: 'detail-reference', ref: `${item.sessionId}/${item.referenceId}` }
  },
}
