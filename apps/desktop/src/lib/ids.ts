let lastUuidMs = -1
let lastUuidSeq = 0

/**
 * Time-ordered UUID (version 7): ids sort by creation time, so image listings
 * can page newest-first from file names alone without reading every record.
 */
export function uuidv7(now = Date.now()): string {
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  let seq: number
  if (now === lastUuidMs) {
    lastUuidSeq = (lastUuidSeq + 1) & 0x0fff
    if (lastUuidSeq === 0) now += 1
    seq = lastUuidSeq
  } else {
    lastUuidMs = now
    // leave headroom in the 12-bit monotonic counter for rapid same-ms calls
    seq = ((bytes[6] & 0x07) << 8) | bytes[7]
    lastUuidSeq = seq
  }
  let time = now
  for (let index = 5; index >= 0; index--) {
    bytes[index] = time % 256
    time = Math.floor(time / 256)
  }
  bytes[6] = 0x70 | ((seq >>> 8) & 0x0f)
  bytes[7] = seq & 0xff
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = [...bytes].map((byte) => byte.toString(16).padStart(2, '0')).join('')
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`
}
