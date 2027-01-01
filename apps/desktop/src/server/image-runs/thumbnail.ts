import { unzlibSync, zlibSync } from 'fflate'
import { processSingleton } from '../process-singleton'

/**
 * Gallery thumbnails. A PNG is decoded here (8-bit and not interlaced, as ComfyUI and the app's uploads write them; any
 * other PNG is left to the caller), scaled down by area averaging to fit a square edge, and encoded as a baseline JPEG,
 * or as a PNG when it has transparency. The codec is pure and synchronous; `thumbnailCache` keeps what it makes.
 */

export type Raster = { width: number; height: number; channels: 3 | 4; data: Uint8Array }
export type Thumbnail = { bytes: Uint8Array; type: 'image/jpeg' | 'image/png' }

const SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10]
/** Bytes per pixel of each PNG colour type at 8 bits: gray, RGB, palette, gray + alpha, RGBA. */
const PNG_CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 }

/** The pixels of an 8-bit, non-interlaced PNG as RGB, or RGBA when some pixel is not opaque; null for any other PNG. */
export function decodePng(bytes: Uint8Array): Raster | null {
  if (bytes.byteLength < 8 || !SIGNATURE.every((value, index) => bytes[index] === value)) return null
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  let width = 0, height = 0, depth = 0, color = -1, interlace = 0
  let palette: Uint8Array | null = null
  let transparency: Uint8Array | null = null
  const parts: Uint8Array[] = []
  let size = 0
  for (let at = 8; at + 8 <= bytes.byteLength;) {
    const length = view.getUint32(at)
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7])
    const start = at + 8
    if (start + length > bytes.byteLength) return null
    if (type === 'IHDR' && length >= 13) {
      width = view.getUint32(start)
      height = view.getUint32(start + 4)
      depth = bytes[start + 8]
      color = bytes[start + 9]
      interlace = bytes[start + 12]
    } else if (type === 'PLTE') palette = bytes.subarray(start, start + length)
    else if (type === 'tRNS') transparency = bytes.subarray(start, start + length)
    else if (type === 'IDAT') { parts.push(bytes.subarray(start, start + length)); size += length }
    else if (type === 'IEND') break
    at = start + length + 4
  }
  const channels = PNG_CHANNELS[color]
  if (!width || !height || depth !== 8 || interlace !== 0 || !channels || (color === 3 && !palette) || !parts.length) return null
  const joined = new Uint8Array(size)
  let offset = 0
  for (const part of parts) { joined.set(part, offset); offset += part.byteLength }
  let raw: Uint8Array
  try { raw = unzlibSync(joined) } catch { return null }
  const stride = width * channels
  if (raw.byteLength < height * (stride + 1)) return null
  const pixels = unfilter(raw, height, stride, channels)
  return pixels ? toRgb(pixels, width, height, color, palette, transparency) : null
}

/** PNG rows without their filters (None, Sub, Up, Average, Paeth); null for an unknown filter. */
function unfilter(raw: Uint8Array, height: number, stride: number, bpp: number): Uint8Array | null {
  const out = new Uint8Array(height * stride)
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)]
    const source = y * (stride + 1) + 1
    const row = y * stride
    const above = row - stride
    switch (filter) {
      case 0:
        out.set(raw.subarray(source, source + stride), row)
        break
      case 1:
        for (let x = 0; x < stride; x++) out[row + x] = raw[source + x] + (x >= bpp ? out[row + x - bpp] : 0)
        break
      case 2:
        for (let x = 0; x < stride; x++) out[row + x] = raw[source + x] + (y ? out[above + x] : 0)
        break
      case 3:
        for (let x = 0; x < stride; x++) out[row + x] = raw[source + x] + (((x >= bpp ? out[row + x - bpp] : 0) + (y ? out[above + x] : 0)) >> 1)
        break
      case 4:
        for (let x = 0; x < stride; x++) {
          const a = x >= bpp ? out[row + x - bpp] : 0
          const b = y ? out[above + x] : 0
          const c = x >= bpp && y ? out[above + x - bpp] : 0
          const p = a + b - c
          const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c)
          out[row + x] = raw[source + x] + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c)
        }
        break
      default:
        return null
    }
  }
  return out
}

/** RGB, or RGBA when some pixel is not opaque, from any of the 8-bit colour types. */
function toRgb(pixels: Uint8Array, width: number, height: number, color: number, palette: Uint8Array | null, transparency: Uint8Array | null): Raster {
  const count = width * height
  // what ComfyUI writes is RGB already, and what the app's uploads write is RGBA: no copy unless it has to drop alpha
  if (color === 2) return { width, height, channels: 3, data: pixels }
  if (color === 6) {
    let opaque = true
    for (let i = 3; i < pixels.length; i += 4) if (pixels[i] !== 255) { opaque = false; break }
    if (!opaque) return { width, height, channels: 4, data: pixels }
    const rgb = new Uint8Array(count * 3)
    for (let i = 0, j = 0; i < pixels.length; i += 4, j += 3) { rgb[j] = pixels[i]; rgb[j + 1] = pixels[i + 1]; rgb[j + 2] = pixels[i + 2] }
    return { width, height, channels: 3, data: rgb }
  }
  const rgba = new Uint8Array(count * 4)
  let opaque = true
  for (let i = 0; i < count; i++) {
    let r: number, g: number, b: number, a = 255
    if (color === 2) { r = pixels[i * 3]; g = pixels[i * 3 + 1]; b = pixels[i * 3 + 2] }
    else if (color === 6) { r = pixels[i * 4]; g = pixels[i * 4 + 1]; b = pixels[i * 4 + 2]; a = pixels[i * 4 + 3] }
    else if (color === 0) { r = g = b = pixels[i] }
    else if (color === 4) { r = g = b = pixels[i * 2]; a = pixels[i * 2 + 1] }
    else {
      const entry = pixels[i]
      r = palette![entry * 3] ?? 0; g = palette![entry * 3 + 1] ?? 0; b = palette![entry * 3 + 2] ?? 0
      a = transparency && entry < transparency.byteLength ? transparency[entry] : 255
    }
    if (a !== 255) opaque = false
    rgba[i * 4] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = a
  }
  if (!opaque) return { width, height, channels: 4, data: rgba }
  const rgb = new Uint8Array(count * 3)
  for (let i = 0; i < count; i++) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2] }
  return { width, height, channels: 3, data: rgb }
}

/** For each output pixel along one axis, the source pixels it covers and how much of each (area coverage, summing to 1). */
function coverage(from: number, to: number): { first: number; weights: Float32Array }[] {
  const ratio = from / to
  return Array.from({ length: to }, (_, index) => {
    const start = index * ratio
    const end = Math.min(from, (index + 1) * ratio)
    const first = Math.floor(start)
    const last = Math.min(from - 1, Math.ceil(end) - 1)
    const weights = new Float32Array(last - first + 1)
    for (let source = first; source <= last; source++) weights[source - first] = (Math.min(source + 1, end) - Math.max(source, start)) / ratio
    return { first, weights }
  })
}

/**
 * The raster scaled down to fit within `edge` on its longest side, its shape kept (never scaled up). Each output pixel
 * is the area average of what it covers; colours are weighted by their alpha so transparent pixels leave no fringe.
 */
export function fitWithin(source: Raster, edge: number): Raster {
  const scale = Math.min(1, edge / Math.max(source.width, source.height))
  if (scale >= 1) return source
  const width = Math.max(1, Math.round(source.width * scale))
  const height = Math.max(1, Math.round(source.height * scale))
  const channels = source.channels
  const alpha = channels === 4
  const columns = coverage(source.width, width)
  const rows = coverage(source.height, height)
  // across: each source row to `width` pixels (premultiplied)
  const across = new Float32Array(width * source.height * channels)
  for (let y = 0; y < source.height; y++) {
    const row = y * source.width
    for (let x = 0; x < width; x++) {
      const { first, weights } = columns[x]
      let r = 0, g = 0, b = 0, a = 0
      for (let k = 0; k < weights.length; k++) {
        const at = (row + first + k) * channels
        const opacity = alpha ? source.data[at + 3] / 255 : 1
        const weight = weights[k] * opacity
        r += source.data[at] * weight; g += source.data[at + 1] * weight; b += source.data[at + 2] * weight
        a += weights[k] * opacity
      }
      const out = (y * width + x) * channels
      across[out] = r; across[out + 1] = g; across[out + 2] = b
      if (alpha) across[out + 3] = a
    }
  }
  // down: each column to `height` pixels
  const data = new Uint8Array(width * height * channels)
  for (let y = 0; y < height; y++) {
    const { first, weights } = rows[y]
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0, a = 0
      for (let k = 0; k < weights.length; k++) {
        const at = ((first + k) * width + x) * channels
        r += across[at] * weights[k]; g += across[at + 1] * weights[k]; b += across[at + 2] * weights[k]
        a += alpha ? across[at + 3] * weights[k] : weights[k]
      }
      const out = (y * width + x) * channels
      const unpremultiply = a > 0 ? 1 / a : 0
      data[out] = Math.round(r * unpremultiply); data[out + 1] = Math.round(g * unpremultiply); data[out + 2] = Math.round(b * unpremultiply)
      if (alpha) data[out + 3] = Math.round(a * 255)
    }
  }
  return { width, height, channels, data }
}

// --- JPEG (baseline, 4:4:4) ---------------------------------------------------------------------------------------

/** Zig-zag position → natural (row-major) index of an 8×8 block. */
const ZIGZAG = [
  0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
  35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
]
/** The JPEG standard's example quantization tables (Annex K.1), natural order. */
const LUMA_QUANT = [
  16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
  18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]
const CHROMA_QUANT = [
  17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
  ...Array<number>(32).fill(99),
]
/** The standard's Huffman tables (Annex K.3): code counts per length 1–16, then the symbols. */
export const HUFFMAN = {
  lumaDc: { counts: [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], symbols: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] },
  chromaDc: { counts: [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], symbols: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] },
  lumaAc: {
    counts: [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d],
    symbols: [
      0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
      0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
      0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
      0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
      0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
      0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
      0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ],
  },
  chromaAc: {
    counts: [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77],
    symbols: [
      0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
      0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
      0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
      0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
      0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
      0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
      0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ],
  },
}

type Codes = { code: Uint16Array; length: Uint8Array }

/** Canonical Huffman codes for a table's symbols. */
function huffmanCodes(table: { counts: number[]; symbols: number[] }): Codes {
  const code = new Uint16Array(256)
  const length = new Uint8Array(256)
  let next = 0
  let index = 0
  for (let bits = 1; bits <= 16; bits++) {
    for (let i = 0; i < table.counts[bits - 1]; i++) {
      code[table.symbols[index]] = next
      length[table.symbols[index]] = bits
      next++
      index++
    }
    next <<= 1
  }
  return { code, length }
}

/** A quantization table at a quality (1–100), IJG scaling, natural order. */
function quantTable(base: number[], quality: number): number[] {
  const q = Math.min(100, Math.max(1, Math.round(quality)))
  const scale = q < 50 ? 5000 / q : 200 - q * 2
  return base.map((value) => Math.min(255, Math.max(1, Math.floor((value * scale + 50) / 100))))
}

/** cos((2x+1)uπ/16)·C(u)/2: one 8-point DCT-II axis of the JPEG transform. */
const DCT = (() => {
  const table = new Float64Array(64)
  for (let u = 0; u < 8; u++) for (let x = 0; x < 8; x++) table[u * 8 + x] = (u ? 1 : Math.SQRT1_2) * Math.cos(((2 * x + 1) * u * Math.PI) / 16) / 2
  return table
})()

class BitWriter {
  bytes: number[] = []
  private value = 0
  private count = 0
  write(code: number, length: number) {
    for (let bit = length - 1; bit >= 0; bit--) {
      this.value = (this.value << 1) | ((code >> bit) & 1)
      if (++this.count === 8) {
        this.bytes.push(this.value)
        // a 0xFF byte in the entropy-coded data is followed by a stuffed zero
        if (this.value === 0xff) this.bytes.push(0)
        this.value = 0
        this.count = 0
      }
    }
  }
  /** Pads the last byte with one bits. */
  flush() {
    if (this.count) this.write((1 << (8 - this.count)) - 1, 8 - this.count)
  }
}

/** Bits needed for a value's magnitude (its JPEG size category). */
function category(value: number): number {
  let magnitude = Math.abs(value)
  let bits = 0
  while (magnitude) { bits++; magnitude >>= 1 }
  return bits
}

/** A value's low `size` bits as JPEG writes them: negative values as their one's complement. */
const valueBits = (value: number, size: number) => value < 0 ? value + (1 << size) - 1 : value

/** A baseline JPEG (4:4:4, no restart markers) of the raster's colour; alpha is ignored. */
export function encodeJpeg(raster: Raster, quality: number): Uint8Array {
  const { width, height, channels, data } = raster
  const luma = quantTable(LUMA_QUANT, quality)
  const chroma = quantTable(CHROMA_QUANT, quality)
  const codes = { lumaDc: huffmanCodes(HUFFMAN.lumaDc), lumaAc: huffmanCodes(HUFFMAN.lumaAc), chromaDc: huffmanCodes(HUFFMAN.chromaDc), chromaAc: huffmanCodes(HUFFMAN.chromaAc) }
  const out: number[] = []
  const word = (value: number) => out.push((value >> 8) & 0xff, value & 0xff)
  const segment = (marker: number, body: number[]) => { word(marker); word(body.length + 2); out.push(...body) }
  word(0xffd8)
  segment(0xffe0, [0x4a, 0x46, 0x49, 0x46, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0])
  segment(0xffdb, [0, ...ZIGZAG.map((index) => luma[index]), 1, ...ZIGZAG.map((index) => chroma[index])])
  segment(0xffc0, [8, height >> 8, height & 0xff, width >> 8, width & 0xff, 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1])
  segment(0xffc4, [
    0x00, ...HUFFMAN.lumaDc.counts, ...HUFFMAN.lumaDc.symbols, 0x10, ...HUFFMAN.lumaAc.counts, ...HUFFMAN.lumaAc.symbols,
    0x01, ...HUFFMAN.chromaDc.counts, ...HUFFMAN.chromaDc.symbols, 0x11, ...HUFFMAN.chromaAc.counts, ...HUFFMAN.chromaAc.symbols,
  ])
  segment(0xffda, [3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0])

  const bits = new BitWriter()
  const block = [new Float64Array(64), new Float64Array(64), new Float64Array(64)]
  const rows = new Float64Array(64)
  const previous = [0, 0, 0]
  const encodeBlock = (samples: Float64Array, table: number[], dc: Codes, ac: Codes, component: number) => {
    // rows, then columns, of the 2-D DCT
    for (let y = 0; y < 8; y++) for (let u = 0; u < 8; u++) {
      let sum = 0
      for (let x = 0; x < 8; x++) sum += DCT[u * 8 + x] * samples[y * 8 + x]
      rows[y * 8 + u] = sum
    }
    const quantized = new Int32Array(64)
    for (let v = 0; v < 8; v++) for (let u = 0; u < 8; u++) {
      let sum = 0
      for (let y = 0; y < 8; y++) sum += DCT[v * 8 + y] * rows[y * 8 + u]
      quantized[v * 8 + u] = Math.round(sum / table[v * 8 + u])
    }
    const difference = quantized[0] - previous[component]
    previous[component] = quantized[0]
    const dcSize = category(difference)
    bits.write(dc.code[dcSize], dc.length[dcSize])
    if (dcSize) bits.write(valueBits(difference, dcSize), dcSize)
    let last = 63
    while (last > 0 && quantized[ZIGZAG[last]] === 0) last--
    let run = 0
    for (let position = 1; position <= last; position++) {
      const value = quantized[ZIGZAG[position]]
      if (value === 0) { run++; continue }
      while (run > 15) { bits.write(ac.code[0xf0], ac.length[0xf0]); run -= 16 }
      const size = category(value)
      const symbol = (run << 4) | size
      bits.write(ac.code[symbol], ac.length[symbol])
      bits.write(valueBits(value, size), size)
      run = 0
    }
    if (last < 63) bits.write(ac.code[0x00], ac.length[0x00])
  }

  for (let top = 0; top < height; top += 8) {
    for (let left = 0; left < width; left += 8) {
      for (let y = 0; y < 8; y++) {
        const sy = Math.min(height - 1, top + y)
        for (let x = 0; x < 8; x++) {
          // past the edge the last row and column repeat
          const at = (sy * width + Math.min(width - 1, left + x)) * channels
          const r = data[at], g = data[at + 1], b = data[at + 2]
          block[0][y * 8 + x] = 0.299 * r + 0.587 * g + 0.114 * b - 128
          block[1][y * 8 + x] = -0.168736 * r - 0.331264 * g + 0.5 * b
          block[2][y * 8 + x] = 0.5 * r - 0.418688 * g - 0.081312 * b
        }
      }
      encodeBlock(block[0], luma, codes.lumaDc, codes.lumaAc, 0)
      encodeBlock(block[1], chroma, codes.chromaDc, codes.chromaAc, 1)
      encodeBlock(block[2], chroma, codes.chromaDc, codes.chromaAc, 2)
    }
  }
  bits.flush()
  const result = new Uint8Array(out.length + bits.bytes.length + 2)
  result.set(out, 0)
  result.set(bits.bytes, out.length)
  result[result.length - 2] = 0xff
  result[result.length - 1] = 0xd9
  return result
}

// --- PNG (thumbnails with transparency) ---------------------------------------------------------------------------

const CRC_TABLE = (() => {
  const table = new Uint32Array(256)
  for (let n = 0; n < 256; n++) {
    let c = n
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    table[n] = c >>> 0
  }
  return table
})()

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff
  for (let i = 0; i < bytes.byteLength; i++) crc = CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8)
  return (crc ^ 0xffffffff) >>> 0
}

function chunk(type: string, body: Uint8Array): Uint8Array {
  const out = new Uint8Array(body.byteLength + 12)
  const view = new DataView(out.buffer)
  view.setUint32(0, body.byteLength)
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i)
  out.set(body, 8)
  view.setUint32(body.byteLength + 8, crc32(out.subarray(4, body.byteLength + 8)))
  return out
}

/** An 8-bit RGB or RGBA PNG of the raster, each row Sub-filtered. */
export function encodePng(raster: Raster): Uint8Array {
  const { width, height, channels, data } = raster
  const stride = width * channels
  const filtered = new Uint8Array(height * (stride + 1))
  for (let y = 0; y < height; y++) {
    const row = y * stride
    const out = y * (stride + 1)
    filtered[out] = 1
    for (let x = 0; x < stride; x++) filtered[out + 1 + x] = data[row + x] - (x >= channels ? data[row + x - channels] : 0)
  }
  const header = new Uint8Array(13)
  const view = new DataView(header.buffer)
  view.setUint32(0, width)
  view.setUint32(4, height)
  header.set([8, channels === 4 ? 6 : 2, 0, 0, 0], 8)
  const parts = [new Uint8Array(SIGNATURE), chunk('IHDR', header), chunk('IDAT', zlibSync(filtered, { level: 6 })), chunk('IEND', new Uint8Array(0))]
  const out = new Uint8Array(parts.reduce((sum, part) => sum + part.byteLength, 0))
  let offset = 0
  for (const part of parts) { out.set(part, offset); offset += part.byteLength }
  return out
}

/** A thumbnail of a PNG fitting `edge`: a JPEG at `quality`, or a PNG when it has transparency; null for a PNG this cannot read. */
export function thumbnail(png: Uint8Array, edge: number, quality: number): Thumbnail | null {
  const decoded = decodePng(png)
  if (!decoded) return null
  const fitted = fitWithin(decoded, edge)
  return fitted.channels === 4 ? { bytes: encodePng(fitted), type: 'image/png' } : { bytes: encodeJpeg(fitted, quality), type: 'image/jpeg' }
}

/**
 * Thumbnails made once and kept in memory, the least recently used dropped past `maxBytes`, one make per key at a time.
 * Making one holds the event loop for some milliseconds, so they are made one after another with a turn of the loop
 * between them: a page of new thumbnails never stalls the server's other requests for long.
 */
export const thumbnailCache = processSingleton('image-runs.thumbnails', () => {
  const entries = new Map<string, Thumbnail>()
  const making = new Map<string, Promise<Thumbnail | null>>()
  let bytes = 0
  let queue: Promise<unknown> = Promise.resolve()
  const remember = (key: string, value: Thumbnail, maxBytes: number) => {
    entries.set(key, value)
    bytes += value.bytes.byteLength
    for (const [oldest, entry] of entries) {
      if (bytes <= maxBytes || entries.size <= 1) break
      entries.delete(oldest)
      bytes -= entry.bytes.byteLength
    }
  }
  return {
    /** The cached thumbnail, else `read` the image and make one; null when there is no image (not kept). */
    async get(key: string, maxBytes: number, read: () => Promise<Uint8Array | null>, make: (image: Uint8Array) => Thumbnail): Promise<Thumbnail | null> {
      const hit = entries.get(key)
      if (hit) {
        entries.delete(key)
        entries.set(key, hit)
        return hit
      }
      const running = making.get(key)
      if (running) return running
      const work = (async () => {
        const image = await read()
        if (!image) return null
        const turn = queue.then(() => new Promise<Thumbnail>((resolve, reject) => setTimeout(() => {
          try { resolve(make(image)) } catch (error) { reject(error) }
        }, 0)))
        queue = turn.catch(() => {})
        const made = await turn
        remember(key, made, maxBytes)
        return made
      })()
      making.set(key, work)
      try { return await work } finally { making.delete(key) }
    },
    /** Drops every entry (tests). */
    clear() { entries.clear(); bytes = 0 },
  }
})
