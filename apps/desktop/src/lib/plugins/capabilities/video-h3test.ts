import type { PictureRef } from '~/lib/pictures/types'
import { createCapability } from '../host/capabilities'

/**
 * Send to H3Test (`video-h3test@1`, provided by the Video plugin): any plugin hands pictures to a new Video › H3Test session as
 * references: guidance for who and what is seen, never a start frame. Plugins acquire it at use and never import the Video plugin's
 * code; an unavailable provider hides the action.
 */

/** A picture the server brings in: any plugin's picture by its ref, copied in through the picture registry (its metadata comes along). */
export type H3TestPicture = { ref: PictureRef; label: string }

/** A picture the popup is opened with; `thumbnailUrl` is the popup's own (never sent to the server). */
export type H3TestOffer = H3TestPicture & { thumbnailUrl?: string }

/** Client: opens the Send to H3Test popup (a session name), then makes the session and opens it. */
export type VideoH3TestClient = { open(pictures: H3TestOffer[]): void }
export const videoH3TestCapability = createCapability<VideoH3TestClient>('video-h3test')

/**
 * How the pictures go and what runs: `layout` `videos` gives every picture a video of its own (as that video's reference picture), `references` puts them all in one video; `auto` starts the loop at once (`mode` `fresh`: an original video each time,
 * `continue`: carry the one video on, inventing as `instructions` say), with the recipe, its LoRAs, the length and the shape given.
 */
export type H3TestSendOptions = {
  layout?: 'videos' | 'references'
  auto?: boolean
  mode?: 'fresh' | 'continue'
  instructions?: string
  recipe?: string
  loras?: { name: string; strength: number | null }[]
  seconds?: number
  aspect?: string
}

/** Server: makes a new H3Test session named `name` from the pictures as `options` say, starts its loop when asked, and answers its id. */
export type VideoH3TestServer = { send(pictures: H3TestPicture[], name: string, options?: H3TestSendOptions): Promise<{ sessionId: string }> }
export const videoH3TestServerCapability = createCapability<VideoH3TestServer>('video-h3test')
