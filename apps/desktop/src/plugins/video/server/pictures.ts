import type { PictureMade, PictureMetadata, PictureRef, StoredPicture } from '~/lib/pictures/types'

/** A picture's metadata as both Video adapters assemble it: what the record derives, with its stored block merged in. */
export function videoPictureMetadata(input: {
  ref: PictureRef; label: string; width: number; height: number; bytes: number; createdAt: number; made: PictureMade | null; stored: StoredPicture
}): PictureMetadata {
  const { stored, ...facts } = input
  return { schema: 'aistudio.picture/1', ...stored, ...facts, contentType: 'image/png' }
}
