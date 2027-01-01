import { test } from 'bun:test'
import { zlibSync } from 'fflate'
import { decodePng, encodeJpeg, encodePng, fitWithin, HUFFMAN, type Raster, thumbnail, thumbnailCache } from '../../src/server/image-runs/thumbnail.ts'

/**
 * Gallery thumbnails (src/server/image-runs/thumbnail.ts): PNGs of every filter decode exactly, scaling averages areas
 * without dark fringes, the JPEG is well formed with valid Huffman tables, and the cache makes each thumbnail once.
 */

function assert(value: unknown, message = 'Assertion failed'): asserts value {
  if (!value) throw new Error(message)
}

/** An RGB PNG built by hand, row `y` written with filter `filters[y % filters.length]` (CRCs left zero: the decoder does not read them). */
function pngWith(width: number, height: number, rgb: Uint8Array, filters: number[]): Uint8Array {
  const stride = width * 3
  const raw = new Uint8Array(height * (stride + 1))
  for (let y = 0; y < height; y++) {
    const filter = filters[y % filters.length]
    raw[y * (stride + 1)] = filter
    for (let x = 0; x < stride; x++) {
      const a = x >= 3 ? rgb[y * stride + x - 3] : 0
      const b = y ? rgb[(y - 1) * stride + x] : 0
      const c = x >= 3 && y ? rgb[(y - 1) * stride + x - 3] : 0
      const p = a + b - c
      const paeth = Math.abs(p - a) <= Math.abs(p - b) && Math.abs(p - a) <= Math.abs(p - c) ? a : Math.abs(p - b) <= Math.abs(p - c) ? b : c
      const predicted = [0, a, b, (a + b) >> 1, paeth][filter]
      raw[y * (stride + 1) + 1 + x] = (rgb[y * stride + x] - predicted) & 0xff
    }
  }
  const chunk = (type: string, body: Uint8Array) => {
    const out = new Uint8Array(body.byteLength + 12)
    new DataView(out.buffer).setUint32(0, body.byteLength)
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i)
    out.set(body, 8)
    return out
  }
  const header = new Uint8Array(13)
  new DataView(header.buffer).setUint32(0, width)
  new DataView(header.buffer).setUint32(4, height)
  header.set([8, 2, 0, 0, 0], 8)
  const parts = [new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', header), chunk('IDAT', zlibSync(raw)), chunk('IEND', new Uint8Array(0))]
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.byteLength, 0))
  let offset = 0
  for (const part of parts) { out.set(part, offset); offset += part.byteLength }
  return out
}

/** A smooth test picture: red across, green down, blue a diagonal wave. */
function picture(width: number, height: number): Uint8Array {
  const rgb = new Uint8Array(width * height * 3)
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const at = (y * width + x) * 3
    rgb[at] = Math.round((x / (width - 1)) * 255)
    rgb[at + 1] = Math.round((y / (height - 1)) * 255)
    rgb[at + 2] = Math.round(127.5 + 127.5 * Math.sin((x + y) / 3))
  }
  return rgb
}

test('a PNG decodes exactly whatever filter each row uses', () => {
  const rgb = picture(13, 10)
  const decoded = decodePng(pngWith(13, 10, rgb, [0, 1, 2, 3, 4]))
  assert(decoded && decoded.width === 13 && decoded.height === 10 && decoded.channels === 3, JSON.stringify(decoded && { ...decoded, data: undefined }))
  assert(decoded.data.every((value, index) => value === rgb[index]), 'every pixel matches')
  assert(decodePng(new Uint8Array([1, 2, 3])) === null, 'not a PNG')
})

test('the PNG encoder round-trips, and an opaque image decodes without its alpha', () => {
  const rgba = new Uint8Array(4 * 3 * 4).map((_, index) => (index * 37) % 256)
  for (let pixel = 0; pixel < 12; pixel++) rgba[pixel * 4 + 3] = pixel === 5 ? 0 : 255
  const translucent: Raster = { width: 4, height: 3, channels: 4, data: rgba }
  const back = decodePng(encodePng(translucent))!
  assert(back.channels === 4 && back.data.every((value, index) => value === rgba[index]), 'RGBA round trip')
  const opaque = rgba.slice()
  opaque[5 * 4 + 3] = 255
  const solid = decodePng(encodePng({ ...translucent, data: opaque }))!
  assert(solid.channels === 3 && solid.data[3] === opaque[4], 'an opaque PNG decodes as RGB')
})

test('scaling down averages the area each pixel covers, keeps the shape, and lets transparent pixels leave no fringe', () => {
  // two by two blocks of 0 and 200: each output pixel is one block's average
  const data = new Uint8Array(4 * 2 * 3)
  for (let x = 0; x < 4; x++) for (let y = 0; y < 2; y++) data.fill(x < 2 ? 0 : 200, (y * 4 + x) * 3, (y * 4 + x) * 3 + 3)
  const fitted = fitWithin({ width: 4, height: 2, channels: 3, data }, 2)
  assert(fitted.width === 2 && fitted.height === 1 && fitted.data.join() === '0,0,0,200,200,200', fitted.data.join())
  assert(fitWithin({ width: 4, height: 2, channels: 3, data }, 8).width === 4, 'never scaled up')
  // a transparent red pixel beside an opaque blue one: blue, half transparent (not purple)
  const mixed = fitWithin({ width: 2, height: 1, channels: 4, data: new Uint8Array([255, 0, 0, 0, 0, 0, 255, 255]) }, 1)
  assert(mixed.data.join() === '0,0,255,128', mixed.data.join())
  // a ratio that splits pixels: a 3-pixel row to 2 keeps the totals
  const thirds = fitWithin({ width: 3, height: 1, channels: 3, data: new Uint8Array([0, 0, 0, 90, 90, 90, 180, 180, 180]) }, 2)
  assert(thirds.data.join() === '30,30,30,150,150,150', thirds.data.join())
})

/** The JPEG's segments up to the scan (marker → bodies), and where the entropy-coded data starts. */
function segments(jpeg: Uint8Array): Map<number, Uint8Array[]> & { scan?: number } {
  const found: Map<number, Uint8Array[]> & { scan?: number } = new Map()
  assert(jpeg[0] === 0xff && jpeg[1] === 0xd8, 'starts with SOI')
  for (let at = 2; at < jpeg.byteLength;) {
    assert(jpeg[at] === 0xff, `a marker at ${at}`)
    const marker = jpeg[at + 1]
    const length = (jpeg[at + 2] << 8) | jpeg[at + 3]
    found.set(marker, [...found.get(marker) ?? [], jpeg.subarray(at + 4, at + 2 + length)])
    if (marker === 0xda) { found.scan = at + 2 + length; break }
    at += 2 + length
  }
  return found
}

test('the JPEG is well formed: its markers, its size, its tables and an end after the scan', () => {
  const jpeg = encodeJpeg({ width: 21, height: 13, channels: 3, data: picture(21, 13) }, 82)
  const found = segments(jpeg)
  assert(jpeg.at(-2) === 0xff && jpeg.at(-1) === 0xd9, 'ends with EOI')
  const frame = found.get(0xc0)![0]
  assert(((frame[1] << 8) | frame[2]) === 13 && ((frame[3] << 8) | frame[4]) === 21 && frame[5] === 3, 'SOF0: 21×13, three components')
  const tables = found.get(0xdb)![0]
  assert(tables.byteLength === 130 && tables.slice(1, 65).every((value) => value >= 1) && tables[65] === 1, 'two quantization tables')
  assert(found.get(0xc4)![0].byteLength === 4 + 4 * 16 + 12 + 162 + 12 + 162, 'four Huffman tables')
  // every run/size symbol a block can need is in each AC table, once; each table is a prefix code
  const symbols = [0x00, 0xf0, ...Array.from({ length: 16 * 10 }, (_, index) => ((index >> 0) % 16 << 4) | (Math.floor(index / 16) + 1))]
  for (const table of [HUFFMAN.lumaAc, HUFFMAN.chromaAc]) {
    assert(table.counts.reduce((sum, count) => sum + count, 0) === table.symbols.length && table.symbols.length === 162, 'counts match the symbols')
    assert([...table.symbols].sort((a, b) => a - b).join() === [...symbols].sort((a, b) => a - b).join(), 'every AC symbol once')
  }
  for (const table of Object.values(HUFFMAN)) assert(table.counts.reduce((sum, count, index) => sum + count / 2 ** (index + 1), 0) < 1, 'a prefix code with no all-ones code')
  // the entropy-coded data never holds a marker: a 0xFF byte is always followed by a stuffed zero
  for (let at = found.scan!; at < jpeg.byteLength - 2; at++) if (jpeg[at] === 0xff) assert(jpeg[at + 1] === 0, `stuffed 0xFF at ${at}`)
})

test('a thumbnail fits its edge: a JPEG for an opaque image, a PNG when it has transparency', () => {
  const opaque = thumbnail(pngWith(64, 32, picture(64, 32), [1, 4]), 16, 82)!
  const frame = segments(opaque.bytes).get(0xc0)![0]
  assert(opaque.type === 'image/jpeg' && ((frame[3] << 8) | frame[4]) === 16 && ((frame[1] << 8) | frame[2]) === 8, 'a 16×8 JPEG')
  const rgba = new Uint8Array(8 * 8 * 4).fill(255)
  rgba[3] = 0
  const clear = thumbnail(encodePng({ width: 8, height: 8, channels: 4, data: rgba }), 4, 82)!
  assert(clear.type === 'image/png' && decodePng(clear.bytes)?.width === 4, 'a 4×4 PNG')
})

test('the thumbnail cache makes each thumbnail once, forgets the least recent past its bytes, and keeps no misses', async () => {
  thumbnailCache.clear()
  let reads = 0
  const read = async () => { reads++; return new Uint8Array(10) }
  const make = (image: Uint8Array) => ({ bytes: new Uint8Array(image.byteLength * 4), type: 'image/jpeg' as const })
  const [a, b] = await Promise.all([thumbnailCache.get('a', 100, read, make), thumbnailCache.get('a', 100, read, make)])
  assert(a === b && reads === 1, 'one read for the same thumbnail asked twice at once')
  await thumbnailCache.get('b', 100, read, make)
  await thumbnailCache.get('c', 100, read, make)
  await thumbnailCache.get('a', 100, read, make)
  assert(reads === 4, `past 100 bytes the least recently used went: ${reads}`)
  assert(await thumbnailCache.get('missing', 100, async () => null, make) === null && await thumbnailCache.get('missing', 100, read, make) !== null, 'a miss is not kept')
  thumbnailCache.clear()
})
