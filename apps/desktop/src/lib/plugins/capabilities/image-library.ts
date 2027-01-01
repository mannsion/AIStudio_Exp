import type { RunParameters } from '~/lib/image-inference/loras'
import type { ComponentType } from 'react'
import type { AgentAttachment } from '~/lib/agents/types'
import { createCapability } from '../host/capabilities'

export type LibraryImageReference = { sessionId: string; imageId: string }
export type PickedLibraryImage = LibraryImageReference & { label: string; sessionName: string; attachment: AgentAttachment }
export type ImageLibraryPickerProps = {
  open: boolean; onOpenChange(open: boolean): void; onPick(images: PickedLibraryImage[]): void
  max?: number; title: string; confirmLabel: string
}
/** `imagesSeen`: the agent's model sees the pictures (thumbnails), else it gets their details only (tags). */
export type ImageLibraryAttachmentsProps = { items: (AgentAttachment & { label?: string })[]; onRemove?: (key: string) => void; imagesSeen?: boolean }
export type ImageLibraryClient = { Picker: ComponentType<ImageLibraryPickerProps>; Attachments: ComponentType<ImageLibraryAttachmentsProps> }
export const imageLibraryCapability = createCapability<ImageLibraryClient>('image-library')

/** Only the stable image metadata needed by consumers crosses the server capability boundary. */
export type LibraryImageMetadata = {
  status: string; workflow: string; prompt: string; parameters: RunParameters
  session: { name: string }; image: { width: number; height: number } | null
}
export type ImageLibraryServer = {
  metadata(sessionId: string, imageId: string): Promise<LibraryImageMetadata | null>
  readImage(sessionId: string, imageId: string): Promise<Uint8Array | null>
  search(sessionId: string | null, query: { query: string; limit: number }): Promise<{ total: number; images: { id: string; sessionId: string; sessionName: string; label: string; tags: string[]; width: number | null; height: number | null; prompt: string }[] }>
}
export const imageLibraryServerCapability = createCapability<ImageLibraryServer>('image-library')
