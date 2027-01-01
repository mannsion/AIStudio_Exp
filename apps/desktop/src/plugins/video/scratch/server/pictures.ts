import type { PictureAdapter } from '~/server/pictures/types'
import { MEDIA_PICTURE_SOURCE, mediaData, mediaPictureAt, parseMediaPictureRef, SCRATCH_ROOT } from '../contracts/storage'
import { mediaMade, mediaStored } from '../domain/pictures'
import { videoPictureMetadata } from '../../server/pictures'
import { createScratchStore } from './store'

/**
 * Video › Scratch's bin pictures as pictures (`scratch-media`, ref `<session>/<media>`): a ready picture's `file.png`. A take's
 * last frame is not one until it is cut into the bin. The stored block is the `picture` of the item's media.json, written
 * through the scratch store's queue.
 */
export const scratchMediaAdapter: PictureAdapter = {
  source: MEDIA_PICTURE_SOURCE,
  plugin: 'video',
  prefixes: [`${SCRATCH_ROOT}/`],
  refOf: mediaPictureAt,
  pathOf(ref) {
    const parsed = parseMediaPictureRef(ref)
    return parsed ? mediaData(parsed.sessionId, parsed.mediaId, 'png') : null
  },
  async metadata(store, ref) {
    const parsed = parseMediaPictureRef(ref)
    if (!parsed) return null
    const scratch = createScratchStore(store)
    const item = await scratch.mediaItem(parsed.sessionId, parsed.mediaId).catch(() => null)
    if (!item || item.kind !== 'picture' || item.state !== 'ready' || item.file?.ext !== 'png' || !item.file.width || !item.file.height) return null
    return videoPictureMetadata({
      ref, label: item.label, width: item.file.width, height: item.file.height, bytes: item.file.bytes, createdAt: item.createdAt,
      made: mediaMade(parsed.sessionId, item), stored: mediaStored(item),
    })
  },
  async update(store, ref, patch) {
    const parsed = parseMediaPictureRef(ref)
    return parsed ? await createScratchStore(store).mergeMediaPicture(parsed.sessionId, parsed.mediaId, patch).catch(() => false) : false
  },
}
