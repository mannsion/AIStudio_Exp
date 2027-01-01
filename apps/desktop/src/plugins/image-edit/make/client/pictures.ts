import type { QueryClient } from '@tanstack/react-query'
import type { DraggedPicture, PictureMetadata } from '~/lib/pictures/types'
import { scratchImageAttachmentContract } from '~/plugins/image-edit/make/contracts/attachments'
import { scratchPictureRef } from '~/plugins/image-edit/make/contracts/picture'
import { copyPicturesIntoSession, scratchThumbnailUrl } from '~/plugins/image-edit/make/client/api'

/** Thumbnail edge, px, of a picture in a drag (what a drop target shows while it takes it). */
const DRAG_THUMBNAIL = 96

/**
 * A Make image as a picture drag item (`startPictureDrag`, the viewer's grip, "Send to"): its ref, label, thumbnail,
 * the metadata when the caller has it at hand, and its own `scratch-image` attachment so an agent's composer takes it as it
 * always did.
 */
export function draggedScratchImage(image: { sessionId: string; imageId: string; label: string }, metadata?: PictureMetadata | null): DraggedPicture {
  return {
    ref: scratchPictureRef(image.sessionId, image.imageId), label: image.label, thumbnailUrl: scratchThumbnailUrl(image.sessionId, image.imageId, DRAG_THUMBNAIL),
    ...(metadata ? { metadata } : {}),
    attachment: scratchImageAttachmentContract.payload({ kind: 'scratch-image', sessionId: image.sessionId, imageId: image.imageId }),
  }
}

/**
 * Copies dropped or picked pictures into a session (server: `copyPicturesIntoSession`), then refreshes what shows its
 * images. Resolves a sentence on what did not go in (a picture that is gone), else null; throws what the server refused.
 */
export async function addPicturesToSession(queryClient: QueryClient, sessionId: string, items: readonly DraggedPicture[]): Promise<string | null> {
  if (!items.length) return null
  try {
    const { missing } = await copyPicturesIntoSession({ data: { sessionId, pictures: items.map((item) => item.ref) } })
    return missing ? `${missing === 1 ? 'A picture is' : `${missing} pictures are`} no longer there, so ${missing === 1 ? 'it was' : 'they were'} not added.` : null
  } finally {
    void queryClient.invalidateQueries({ queryKey: ['scratch-images'] })
    void queryClient.invalidateQueries({ queryKey: ['image-sessions'] })
    void queryClient.invalidateQueries({ queryKey: ['image-session', sessionId] })
  }
}
