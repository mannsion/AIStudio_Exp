/**
 * A small EXIF reader for JPEG files (no dependency): the date a photo was taken and the camera. Pure; give it the first
 * bytes of the file (the EXIF block sits in the first 64 KB). Anything it does not understand reads as missing.
 */
export type ExifFacts = { taken: string | null; camera: string | null }

const NONE: ExifFacts = { taken: null, camera: null }
const TAG = { make: 0x010f, model: 0x0110, dateTime: 0x0132, exifIfd: 0x8769, original: 0x9003, digitized: 0x9004 }

/** "2024:05:17 14:03:09" as "2024-05-17T14:03:09" (the camera's clock, no zone); null for anything else (all zeros included). */
export function exifDate(text: string): string | null {
  const match = /^(\d{4}):(\d{2}):(\d{2})[ T](\d{2}):(\d{2}):(\d{2})/.exec(text.trim())
  if (!match || match[1] === '0000') return null
  return `${match[1]}-${match[2]}-${match[3]}T${match[4]}:${match[5]}:${match[6]}`
}

export function readExif(bytes: Uint8Array): ExifFacts {
  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) return NONE
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  for (let at = 2; at + 4 <= bytes.length;) {
    if (bytes[at] !== 0xff) return NONE
    const marker = bytes[at + 1]!
    if (marker === 0xff) { at++; continue }
    if (marker === 0xda || marker === 0xd9) return NONE
    const length = view.getUint16(at + 2)
    if (marker === 0xe1 && length >= 8 && String.fromCharCode(...bytes.subarray(at + 4, at + 10)) === 'Exif\0\0') {
      try { return readTiff(view, at + 10, Math.min(bytes.length, at + 2 + length)) } catch { return NONE }
    }
    at += 2 + length
  }
  return NONE
}

function readTiff(view: DataView, start: number, end: number): ExifFacts {
  const little = view.getUint16(start) === 0x4949
  if (!little && view.getUint16(start) !== 0x4d4d) return NONE
  const u16 = (at: number) => view.getUint16(at, little)
  const u32 = (at: number) => view.getUint32(at, little)
  if (u16(start + 2) !== 42) return NONE
  const ascii = (entry: number): string => {
    const count = u32(entry + 4)
    const at = count <= 4 ? entry + 8 : start + u32(entry + 8)
    if (at < start || at + count > end) return ''
    let text = ''
    for (let i = 0; i < count; i++) { const code = view.getUint8(at + i); if (!code) break; text += String.fromCharCode(code) }
    return text.trim()
  }
  /** The entries of an IFD by tag. */
  const entries = (offset: number): Map<number, number> => {
    const found = new Map<number, number>()
    const at = start + offset
    if (at + 2 > end) return found
    const count = Math.min(u16(at), 512)
    for (let i = 0; i < count; i++) {
      const entry = at + 2 + i * 12
      if (entry + 12 > end) break
      found.set(u16(entry), entry)
    }
    return found
  }
  const main = entries(u32(start + 4))
  const text = (map: Map<number, number>, tag: number) => map.has(tag) ? ascii(map.get(tag)!) : ''
  const pointer = main.get(TAG.exifIfd)
  const sub = pointer !== undefined ? entries(u32(pointer + 8)) : new Map<number, number>()
  const taken = exifDate(text(sub, TAG.original)) ?? exifDate(text(sub, TAG.digitized)) ?? exifDate(text(main, TAG.dateTime))
  const make = text(main, TAG.make)
  const model = text(main, TAG.model)
  const camera = model ? (make && !model.toLowerCase().startsWith(make.toLowerCase()) ? `${make} ${model}` : model) : make || null
  return { taken, camera }
}
