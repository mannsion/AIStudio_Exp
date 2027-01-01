import type { AgentAttachment } from '~/lib/agents/types'
import type { DraggedPicture } from '~/lib/pictures/types'
import { agentAttachmentPayload, parseAgentAttachment } from '~/plugins/registry/attachments'

/**
 * The drag payload between things that can be attached (a scratchpad gallery tile, the viewer's image) and the agent
 * composer's drop zone: any installed attachment kind with its label, checked by the attachment registry on both ends.
 * Kept separate from React so sources, the drop zone and tests share it.
 */
export const AGENT_ATTACHMENT_MIME = 'application/x-aistudio-attachment'

export type DraggedAttachment = AgentAttachment & { label: string }

/** Several items (a multi-selection) drag as one JSON list under the same MIME type. */
export function encodeAgentAttachmentDrag(items: DraggedAttachment[]): string {
  return JSON.stringify(items.map(({ label, ...attachment }) => ({ attachment: agentAttachmentPayload(attachment as AgentAttachment), label })))
}

/** Reads back what `encodeAgentAttachmentDrag` wrote; never throws, and drops anything the registry does not accept. */
export function decodeAgentAttachmentDrag(raw: string): DraggedAttachment[] {
  let parsed: unknown
  try { parsed = JSON.parse(raw) } catch { return [] }
  return (Array.isArray(parsed) ? parsed : [parsed]).flatMap((item) => {
    if (!item || typeof item !== 'object' || typeof (item as { label?: unknown }).label !== 'string') return []
    try { return [{ ...parseAgentAttachment((item as { attachment: unknown }).attachment), label: (item as { label: string }).label }] } catch { return [] }
  })
}

/** True when a drag carries our attachment MIME (safe during `dragover`, where `getData` is unavailable). */
export function isAgentAttachmentDrag(event: { dataTransfer: DataTransfer | null }): boolean {
  return Boolean(event.dataTransfer?.types.includes(AGENT_ATTACHMENT_MIME))
}

/** Puts the payload (and a plain-text fallback) on a drag starting from something attachable. */
export function startAgentAttachmentDrag(event: { dataTransfer: DataTransfer }, items: DraggedAttachment[]) {
  event.dataTransfer.setData(AGENT_ATTACHMENT_MIME, encodeAgentAttachmentDrag(items))
  event.dataTransfer.setData('text/plain', items.map((item) => item.label).join(', '))
  event.dataTransfer.effectAllowed = 'copy'
}

/** A dragged picture as an agent attachment: its plugin's own when it has one, else the shared `picture` kind. */
export function pictureAttachment(item: DraggedPicture): DraggedAttachment {
  return { ...(item.attachment ?? { kind: 'picture', source: item.ref.source, ref: item.ref.ref }), label: item.label }
}
