import { decodePng, encodeJpeg, encodePng, fitWithin } from '~/server/image-runs/thumbnail'

/** Up to this size a picture that needs no scaling goes as the PNG it is (lossless); a bigger opaque one goes as a JPEG. */
const LOSSLESS_BYTES = 6_000_000
/** Visually lossless for a run's input; every run's result is saved as a PNG again. */
const JPEG_QUALITY = 95

const turn = () => new Promise((resolve) => setTimeout(resolve, 0))

/**
 * What a run is sent of a picture: never more than it works with. Pictures travel base64 inside Conductor's job request,
 * so a phone photo's PNG (tens of megabytes) would not fit: a picture larger than `cover` (the size the run works at) is
 * scaled down to still cover it (area average, so nothing aliases), and an opaque one bigger than a few megabytes goes as
 * a JPEG of high quality (ComfyUI reads either). A picture with transparency stays a PNG. The work yields between its
 * steps, so a large picture never holds the server for long. `cover` null keeps the picture's own size.
 */
export async function workingSource(png: Uint8Array, cover: { width: number; height: number } | null, name: string): Promise<{ name: string; bytes: Uint8Array }> {
  const raster = decodePng(png)
  if (!raster) return { name: `${name}.png`, bytes: png }
  const scale = cover ? Math.min(1, Math.max(cover.width / raster.width, cover.height / raster.height)) : 1
  if (scale >= 1 && (raster.channels === 4 || png.byteLength <= LOSSLESS_BYTES)) return { name: `${name}.png`, bytes: png }
  await turn()
  const fitted = scale < 1 ? fitWithin(raster, Math.ceil(Math.max(raster.width, raster.height) * scale)) : raster
  await turn()
  if (fitted.channels === 4) return { name: `${name}.png`, bytes: encodePng(fitted) }
  return { name: `${name}.jpg`, bytes: encodeJpeg(fitted, JPEG_QUALITY) }
}
