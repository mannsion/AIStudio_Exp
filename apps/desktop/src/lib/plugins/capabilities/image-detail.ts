import type { PictureRef } from '~/lib/pictures/types'
import { createCapability } from '../host/capabilities'

/**
 * Send to Detail (`image-detail@1`, provided by the Image plugin): any plugin hands pictures to Image › Edit › Detail, as a
 * new session or into an existing one, as its main picture or as references. Plugins acquire it at use and never import
 * the Image plugin's code; an unavailable provider hides the action.
 */

/** Where the pictures go: a new session (named) or an existing one; the first picture becomes the main one when `firstAs` says so, the rest are references. */
export type DetailTarget = { session: { new: string } | { id: string }; firstAs: 'main' | 'reference' }
/** A picture the server brings in: any plugin's picture by its ref, copied in through the picture registry (its metadata, vision and judge come along with a `copied` lineage step). */
export type DetailPicture = { kind: 'picture'; ref: PictureRef; label: string }

/** A picture the popup is opened with; `thumbnailUrl` is the popup's own (never sent to the server). */
export type DetailOffer = { kind: 'picture'; ref: PictureRef; label: string; thumbnailUrl?: string }

/** Client: opens the Send to Detail popup (new session with a prefilled name, or an existing one; the first picture as main or reference), then opens the session. */
export type ImageDetailClient = { open(pictures: DetailOffer[]): void }
export const imageDetailCapability = createCapability<ImageDetailClient>('image-detail')

/** Server: brings pictures into a session and answers its id; `sessions` lists the open workspace's sessions for the popup. */
export type ImageDetailServer = {
  send(pictures: DetailPicture[], target: DetailTarget): Promise<{ sessionId: string }>
  sessions(): Promise<{ id: string; name: string; updatedAt: number }[]>
}
export const imageDetailServerCapability = createCapability<ImageDetailServer>('image-detail')
