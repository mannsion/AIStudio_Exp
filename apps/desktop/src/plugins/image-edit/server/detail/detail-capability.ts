import type { PictureRef, StoredPicture } from '~/lib/pictures/types'
import type { DetailOrigin } from '../../contracts/detail'
import type { DetailPicture, DetailTarget, ImageDetailServer } from '~/lib/plugins/capabilities/image-detail'
import type { DetailStore } from '../context'

/**
 * The `image-detail@1` server capability: any plugin hands pictures to Image › Edit › Detail, as a new session or into an
 * existing one. The first picture becomes the main picture (or a reference) as `firstAs` says; the rest are references,
 * each named from its label (made word-safe and unique by the store). Every picture is a copy through the picture registry,
 * so its metadata, vision and judge travel with it.
 */
export type DetailCapabilityDeps = {
  store: DetailStore
  /** Copies a picture in through the picture registry (`copyInto`): its PNG and the stored block to keep (everything it knew, one more `copied` lineage step). Null when it is gone. */
  copy: (ref: PictureRef) => Promise<{ png: Uint8Array; stored: StoredPicture } | null>
}

const NEW_SESSION = 'Detail session'

export function createImageDetailServer(deps: DetailCapabilityDeps): ImageDetailServer {
  /** A picture's bytes, where it came from, its label and the block to keep. */
  async function read(picture: DetailPicture): Promise<{ png: Uint8Array; origin: DetailOrigin; label: string; stored: StoredPicture }> {
    const label = picture.label.trim() || 'Picture'
    const copied = await deps.copy(picture.ref)
    if (!copied) throw new Error(`"${label}" is not finished or no longer exists.`)
    return { png: copied.png, origin: { by: 'picture', source: picture.ref.source, ref: picture.ref.ref, label }, label, stored: copied.stored }
  }

  return {
    async send(pictures: DetailPicture[], target: DetailTarget): Promise<{ sessionId: string }> {
      if (!pictures.length) throw new Error('There is nothing to send.')
      const existing = 'id' in target.session ? target.session.id : null
      if (existing && !(await deps.store.session(existing))) throw new Error('That session no longer exists.')
      // read every picture first, so a missing one refuses the whole send before a session is made
      const found = []
      for (const picture of pictures) found.push(await read(picture))
      const made = existing ? null : await deps.store.createSession({ name: ('new' in target.session ? target.session.new.trim() : '') || found[0]!.label || NEW_SESSION })
      const sessionId = existing ?? made!.id
      try {
        for (const [index, item] of found.entries()) {
          const main = index === 0 && target.firstAs === 'main'
          await deps.store.importImage(sessionId, { png: item.png, name: item.label, origin: item.origin, role: main ? 'main' : 'reference', picture: item.stored })
        }
      } catch (error) {
        // a session this send made goes again: nothing half-sent is left behind
        if (made) await deps.store.deleteSession(made.id).catch(() => {})
        throw error
      }
      return { sessionId }
    },

    async sessions() {
      return (await deps.store.sessions()).map((item) => ({ id: item.id, name: item.name, updatedAt: item.updatedAt }))
    },
  }
}
