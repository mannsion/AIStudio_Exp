import { decodePng, encodeJpeg, encodePng, fitWithin } from '~/server/image-runs/thumbnail'
import type { PictureInput } from './types'

/** Up to this size a picture that needs no scaling goes as the PNG it is (lossless); a bigger opaque one goes as a JPEG. */
const LOSSLESS_BYTES = 6_000_000
/** Visually lossless for a run's input; every run's result is saved as a PNG again. */
const JPEG_QUALITY = 95

const turn = () => new Promise((resolve) => setTimeout(resolve, 0))

/**
 * What a run is sent of a picture: never more than it works with. Pictures travel base64 inside Conductor's job request, so
 * a phone photo's PNG (tens of megabytes) would not fit: a picture larger than `cover` (the size the run works at) is scaled
 * down to still cover it (area average, so nothing aliases), and an opaque one bigger than a few megabytes goes as a JPEG of
 * high quality (ComfyUI reads either). A picture with transparency stays a PNG. The work yields between its steps, so a large
 * picture never holds the server for long. `cover` null keeps the picture's own size. (The same rule as Image › Edit's
 * `workingSource`, which moves here when that plugin moves to the shared picture jobs.)
 */
export async function workingSource(picture: PictureInput, cover: { width: number; height: number } | null): Promise<PictureInput> {
  const stem = picture.name.replace(/\.[A-Za-z0-9]+$/, '')
  const raster = decodePng(picture.bytes)
  if (!raster) return picture
  const scale = cover ? Math.min(1, Math.max(cover.width / raster.width, cover.height / raster.height)) : 1
  if (scale >= 1 && (raster.channels === 4 || picture.bytes.byteLength <= LOSSLESS_BYTES)) return picture
  await turn()
  const fitted = scale < 1 ? fitWithin(raster, Math.ceil(Math.max(raster.width, raster.height) * scale)) : raster
  await turn()
  if (fitted.channels === 4) return { name: `${stem}.png`, bytes: encodePng(fitted) }
  return { name: `${stem}.jpg`, bytes: encodeJpeg(fitted, JPEG_QUALITY) }
}
