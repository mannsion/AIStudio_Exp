import { defaultStoredPicture } from '~/lib/pictures/carry'
import type { PictureMade, StoredPicture } from '~/lib/pictures/types'
import { mediaPictureRef } from '../contracts/storage'
import type { MediaItem } from '../contracts/types'

/** The bin picture's stored block: its own, else what a picture from before pictures carried metadata reads as. */
export function mediaStored(item: MediaItem): StoredPicture {
  if (item.picture) return item.picture
  const by = item.origin.by === 'generate' ? 'generated' : item.origin.by === 'edit' ? 'edited' : item.origin.by === 'frame' ? 'frame' : 'derived'
  return defaultStoredPicture(by)
}

/** How a model run made the picture, when one did (a copy, a frame cut from a take, an old upload have none). */
export function mediaMade(sessionId: string, item: MediaItem): PictureMade | null {
  const origin = item.origin
  if (origin.by === 'generate') {
    return { operation: 'generate', workflow: null, prompt: origin.prompt, negative: null, model: origin.model, loras: origin.loras, seed: origin.seed, steps: origin.steps, references: [] }
  }
  if (origin.by === 'edit') {
    return {
      operation: 'edit', workflow: null, prompt: origin.instruction, negative: null, model: origin.model, loras: [], seed: origin.seed, steps: null,
      references: origin.references.map((id) => mediaPictureRef(sessionId, id)),
    }
  }
  return null
}
