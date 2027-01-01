import * as v from 'valibot'
import { agentIdSchema } from '~/lib/agents/validation'
import type { DraggedPicture, PictureRef } from '~/lib/pictures/types'
import type { AgentAttachment } from '~/lib/agents/types'

/**
 * Image Edit's pictures (src/lib/pictures/types.ts): three sources, each with its own ref.
 *   edit-version       a Bulk version, ref `<boardId>/<stackId>/<versionId>`
 *   detail-version     a Detail version, ref `<sessionId>/<versionId>`
 *   detail-reference   a Detail reference, ref `<sessionId>/<referenceId>`
 */
export const EDIT_PICTURE_SOURCE = 'edit-version'
export const DETAIL_VERSION_SOURCE = 'detail-version'
export const DETAIL_REFERENCE_SOURCE = 'detail-reference'

export const editPictureRef = (boardId: string, stackId: string, versionId: string): PictureRef => ({ source: EDIT_PICTURE_SOURCE, ref: `${boardId}/${stackId}/${versionId}` })
export const detailVersionRef = (sessionId: string, versionId: string): PictureRef => ({ source: DETAIL_VERSION_SOURCE, ref: `${sessionId}/${versionId}` })
export const detailReferenceRef = (sessionId: string, referenceId: string): PictureRef => ({ source: DETAIL_REFERENCE_SOURCE, ref: `${sessionId}/${referenceId}` })

const ids = (ref: PictureRef, source: string, count: number): string[] | null => {
  if (ref.source !== source) return null
  const parts = ref.ref.split('/')
  return parts.length === count && parts.every((part) => v.is(agentIdSchema, part)) ? parts : null
}

export function parseEditPictureRef(ref: PictureRef): { boardId: string; stackId: string; versionId: string } | null {
  const parts = ids(ref, EDIT_PICTURE_SOURCE, 3)
  return parts && { boardId: parts[0]!, stackId: parts[1]!, versionId: parts[2]! }
}
export function parseDetailVersionRef(ref: PictureRef): { sessionId: string; versionId: string } | null {
  const parts = ids(ref, DETAIL_VERSION_SOURCE, 2)
  return parts && { sessionId: parts[0]!, versionId: parts[1]! }
}
export function parseDetailReferenceRef(ref: PictureRef): { sessionId: string; referenceId: string } | null {
  const parts = ids(ref, DETAIL_REFERENCE_SOURCE, 2)
  return parts && { sessionId: parts[0]!, referenceId: parts[1]! }
}

/** A drag of a Bulk version: its ref, a thumbnail, and the `edit-image` attachment an agent composer takes it as. */
export function editVersionDrag(input: { boardId: string; stackId: string; versionId: string; label: string; thumbnailUrl: string }): DraggedPicture {
  const attachment: AgentAttachment = { kind: 'edit-image', boardId: input.boardId, stackId: input.stackId, versionId: input.versionId, label: input.label }
  return { ref: editPictureRef(input.boardId, input.stackId, input.versionId), label: input.label, thumbnailUrl: input.thumbnailUrl, attachment }
}

/** A drag of a Detail version (`detail-image` attachment). */
export function detailVersionDrag(input: { sessionId: string; versionId: string; label: string; thumbnailUrl: string }): DraggedPicture {
  const attachment: AgentAttachment = { kind: 'detail-image', sessionId: input.sessionId, versionId: input.versionId, label: input.label }
  return { ref: detailVersionRef(input.sessionId, input.versionId), label: input.label, thumbnailUrl: input.thumbnailUrl, attachment }
}

/** A drag of a Detail reference (`detail-image` attachment). */
export function detailReferenceDrag(input: { sessionId: string; referenceId: string; label: string; thumbnailUrl: string }): DraggedPicture {
  const attachment: AgentAttachment = { kind: 'detail-image', sessionId: input.sessionId, referenceId: input.referenceId, label: input.label }
  return { ref: detailReferenceRef(input.sessionId, input.referenceId), label: input.label, thumbnailUrl: input.thumbnailUrl, attachment }
}
