import { createAgentAttachmentRegistry } from '~/lib/agents/attachments'
import { pictureAttachmentContract } from '~/lib/pictures/attachment'
import { scratchImageAttachmentContract } from '../image-edit/make/contracts/attachments'
import { detailImageAttachmentContract, editImageAttachmentContract } from '../image-edit/contracts/attachments'
import { forgeLoraAttachmentContract, forgeRenderAttachmentContract } from '../model-studio/contracts/attachments'

/** Installed wire contracts are pure and available even when a plugin's runtime is disabled. */
const registry = createAgentAttachmentRegistry([scratchImageAttachmentContract, editImageAttachmentContract, detailImageAttachmentContract, forgeLoraAttachmentContract, forgeRenderAttachmentContract, pictureAttachmentContract])
export const parseAgentAttachment = registry.parse
export const parseStoredAgentAttachment = registry.stored
export const agentAttachmentPayload = registry.payload
export const agentAttachmentKey = registry.key
/** The picture an attachment is (any plugin's kind), for chips and thumbnails; null when it is none. */
export const agentAttachmentPicture = registry.picture
