import * as v from 'valibot'
import type { AgentAttachmentContract } from '../agents/attachments'
import type { AgentAttachment } from '../agents/types'

/** Any plugin's picture, attached to an agent request (dragged from anywhere, or picked): its `PictureRef`. */
const schema = v.strictObject({
  kind: v.literal('picture'),
  source: v.pipe(v.string(), v.regex(/^[a-z][a-z0-9-]*$/), v.maxLength(64)),
  ref: v.pipe(v.string(), v.minLength(1), v.maxLength(1024)),
})
export type PictureAttachment = v.InferOutput<typeof schema>
export const parsePictureAttachment = (value: unknown): PictureAttachment => v.parse(schema, value)
const payload = (value: AgentAttachment) => parsePictureAttachment({ kind: value.kind, source: value.source, ref: value.ref })
export const pictureAttachmentContract: AgentAttachmentContract = {
  kind: 'picture', parse: parsePictureAttachment, payload, key: (value) => { const item = payload(value); return `picture:${item.source}:${item.ref}` },
  picture: (value) => { const item = payload(value); return { source: item.source, ref: item.ref } },
}
