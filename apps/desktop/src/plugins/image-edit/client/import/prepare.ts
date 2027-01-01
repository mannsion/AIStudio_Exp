import { sha256Hex } from '~/lib/sha256'
import { readExif } from './exif'

/**
 * Prepares one picture file for Image › Import in the browser: decodes it (whatever the browser reads: PNG, JPEG, WebP,
 * GIF, BMP, AVIF), scales it down to the policy's longest edge, encodes a PNG, and takes the facts of the ORIGINAL file
 * (format, bytes, SHA-256, size, and for JPEGs the EXIF date and camera).
 */
export type ImportLimits = { maxEdge: number; maxBytes: number }
export type Prepared = {
  png: Blob
  name: string
  format: string
  bytes: number
  sha256: string
  width: number
  height: number
  taken: string | null
  camera: string | null
}

/** The size a picture shrinks to so neither side exceeds `maxEdge`; unchanged when it already fits. */
export function fitEdge(width: number, height: number, maxEdge: number): { width: number; height: number } {
  if (width <= 0 || height <= 0 || maxEdge <= 0) return { width, height }
  const scale = Math.min(1, maxEdge / Math.max(width, height))
  return scale === 1 ? { width, height } : { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) }
}

/** The file's format from its first bytes, else from its type or extension. */
export function formatOf(head: Uint8Array, file: { name: string; type: string }): string {
  const at = (offset: number, text: string) => [...text].every((char, index) => head[offset + index] === char.charCodeAt(0))
  if (head[0] === 0x89 && at(1, 'PNG')) return 'png'
  if (head[0] === 0xff && head[1] === 0xd8) return 'jpeg'
  if (at(0, 'GIF8')) return 'gif'
  if (at(0, 'RIFF') && at(8, 'WEBP')) return 'webp'
  if (at(0, 'BM')) return 'bmp'
  if (at(4, 'ftyp') && (at(8, 'avif') || at(8, 'avis'))) return 'avif'
  const named = /\.([a-z0-9]{1,8})$/i.exec(file.name)?.[1]?.toLowerCase() ?? file.type.replace(/^image\//, '')
  return (named === 'jpg' ? 'jpeg' : named).replace(/[^a-z0-9]/g, '').slice(0, 16) || 'image'
}

const toBlob = (canvas: HTMLCanvasElement) => new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))

async function encode(bitmap: ImageBitmap, width: number, height: number): Promise<Blob> {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d')
  if (!context) throw new Error('This browser cannot prepare images for upload.')
  context.drawImage(bitmap, 0, 0, width, height)
  const png = await toBlob(canvas)
  if (!png) throw new Error('It could not be converted to PNG.')
  return png
}

export async function preparePicture(file: File, limits: ImportLimits): Promise<Prepared> {
  const buffer = await file.arrayBuffer()
  const head = new Uint8Array(buffer, 0, Math.min(buffer.byteLength, 262144))
  const format = formatOf(head, file)
  let bitmap: ImageBitmap
  try { bitmap = await createImageBitmap(new Blob([buffer], { type: file.type || `image/${format}` }), { imageOrientation: 'from-image' }) } catch {
    throw new Error(`This browser cannot read ${format.toUpperCase()} pictures.`)
  }
  try {
    const sha256 = await sha256Hex(buffer)
    let size = fitEdge(bitmap.width, bitmap.height, limits.maxEdge)
    let png = await encode(bitmap, size.width, size.height)
    // a photo that is still over the byte limit as a PNG is scaled down further until it fits
    for (let tries = 0; png.size > limits.maxBytes && tries < 4; tries++) {
      size = fitEdge(size.width, size.height, Math.floor(Math.max(size.width, size.height) * Math.sqrt(limits.maxBytes / png.size) * 0.9))
      png = await encode(bitmap, size.width, size.height)
    }
    if (png.size > limits.maxBytes) throw new Error(`It is too large even after scaling down (${Math.round(png.size / 1_000_000)} MB).`)
    const exif = format === 'jpeg' ? readExif(head) : { taken: null, camera: null }
    return {
      png, name: file.name.trim() || 'Picture', format, bytes: file.size, sha256,
      width: bitmap.width, height: bitmap.height, taken: exif.taken, camera: exif.camera,
    }
  } finally {
    bitmap.close()
  }
}
