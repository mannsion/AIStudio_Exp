/**
 * ComfyUI's INT8 ConvRot weights (layer format `int8_tensorwise` with `convrot`, Comfy-Org's official
 * `*_int8_convrot.safetensors`): every group of `groupSize` inputs of each weight row is rotated by a regular Hadamard
 * matrix H (the normalized Kronecker power of the 4×4 regular Hadamard; symmetric and orthogonal, so W·Hᵀ = W·H), and
 * the rotated rows are quantized to INT8 with one float32 scale per output row (max |row| / 127, rounded half to even,
 * clamped to [-128, 127]). Comfy Kitchen rotates activations the same way at run time, so W·x keeps its value while the
 * rotation spreads outliers across the group. This mirrors comfy_kitchen's `quantize_int8_convrot_weight` (rotation,
 * then `quantize_int8_rowwise`), computed in float32 throughout. Pure: typed arrays in, typed arrays out; the library's
 * converter streams files through it (`library/src/convert.ts`).
 */

/** Whether ConvRot takes this group size: a power of 4, at least 4 (comfy_kitchen's `_build_hadamard`). */
export function isConvrotGroupSize(size: number): boolean {
  if (!Number.isInteger(size) || size < 4) return false
  let current = size
  while (current > 1) {
    if (current % 4 !== 0) return false
    current /= 4
  }
  return true
}

/**
 * Rotates every group of `groupSize` values of each row of `values` (rows of `cols` values) in place: x ← x·H. Applies
 * the 4×4 regular Hadamard along each base-4 digit of the index within the group (the Kronecker factors), then the
 * 1/√groupSize normalization.
 */
export function convrotRotate(values: Float32Array, cols: number, groupSize: number): void {
  if (!isConvrotGroupSize(groupSize)) throw new Error(`ConvRot group size must be a power of 4, not ${groupSize}.`)
  if (cols % groupSize !== 0) throw new Error(`${cols} inputs do not split into groups of ${groupSize}.`)
  if (values.length % cols !== 0) throw new Error(`${values.length} values are not whole rows of ${cols}.`)
  const norm = 1 / Math.sqrt(groupSize)
  for (let start = 0; start < values.length; start += groupSize) {
    for (let stride = 1; stride < groupSize; stride *= 4) {
      const span = stride * 4
      for (let block = start; block < start + groupSize; block += span) {
        for (let offset = block; offset < block + stride; offset++) {
          const a = values[offset], b = values[offset + stride], c = values[offset + 2 * stride], d = values[offset + 3 * stride]
          // [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]]
          values[offset] = a + b + c - d
          values[offset + stride] = a + b - c + d
          values[offset + 2 * stride] = a - b + c + d
          values[offset + 3 * stride] = -a + b + c + d
        }
      }
    }
    for (let index = start; index < start + groupSize; index++) values[index] *= norm
  }
}

/** Round half to even, as torch's `round` does. */
function roundHalfEven(value: number): number {
  const floor = Math.floor(value)
  const diff = value - floor
  if (diff > 0.5) return floor + 1
  if (diff < 0.5) return floor
  return floor % 2 === 0 ? floor : floor + 1
}

/** Per-row INT8: each row's scale is max |row| / 127 (at least 1e-30), each value its rounded quotient, clamped to [-128, 127]. */
export function quantizeRowsInt8(values: Float32Array, cols: number): { q: Int8Array; scales: Float32Array } {
  if (cols <= 0 || values.length % cols !== 0) throw new Error(`${values.length} values are not whole rows of ${cols}.`)
  const rows = values.length / cols
  const q = new Int8Array(values.length)
  const scales = new Float32Array(rows)
  for (let row = 0; row < rows; row++) {
    const start = row * cols
    let max = 0
    for (let index = start; index < start + cols; index++) {
      const magnitude = Math.abs(values[index])
      if (magnitude > max) max = magnitude
    }
    const scale = Math.fround(Math.max(Math.fround(max / 127), 1e-30))
    scales[row] = scale
    for (let index = start; index < start + cols; index++) {
      const rounded = roundHalfEven(values[index] / scale)
      q[index] = rounded > 127 ? 127 : rounded < -128 ? -128 : rounded
    }
  }
  return { q, scales }
}

/** A weight's rows rotated and quantized: what one ConvRot layer stores (`weight` int8 [out, in], `weight_scale` float32 [out, 1]). */
export function quantizeConvrot(values: Float32Array, cols: number, groupSize: number): { q: Int8Array; scales: Float32Array } {
  convrotRotate(values, cols, groupSize)
  return quantizeRowsInt8(values, cols)
}

/** The float dtypes a weight can be converted from. */
export const FLOAT_DTYPES = ['BF16', 'F16', 'F32'] as const
export type FloatDtype = (typeof FLOAT_DTYPES)[number]
/** The fp8 dtypes a weight can be read from: multiplied out by its scale first (scaled fp8), or as it is (a plain cast). */
export const FP8_DTYPES = ['F8_E4M3', 'F8_E5M2'] as const
export type Fp8Dtype = (typeof FP8_DTYPES)[number]
/** Every dtype `floatsOf` reads. */
export type SourceDtype = FloatDtype | Fp8Dtype

const F16_EXPONENT = 0x7c00
const F16_MANTISSA = 0x03ff

/** A half-precision bit pattern as a number. */
function halfToFloat(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1
  const exponent = (bits & F16_EXPONENT) >> 10
  const mantissa = bits & F16_MANTISSA
  if (exponent === 0) return sign * mantissa * 2 ** -24
  if (exponent === 0x1f) return mantissa ? Number.NaN : sign * Number.POSITIVE_INFINITY
  return sign * (1 + mantissa / 1024) * 2 ** (exponent - 15)
}

/**
 * The 256 values of an fp8 byte: E4M3 as torch's `float8_e4m3fn` (bias 7, no infinities, 0x7f and 0xff are NaN) and E5M2
 * (bias 15, IEEE infinities and NaNs); both have subnormals.
 */
function fp8Table(dtype: Fp8Dtype): Float32Array {
  const [exponentBits, mantissaBits, bias] = dtype === 'F8_E4M3' ? [4, 3, 7] : [5, 2, 15]
  const table = new Float32Array(256)
  const top = (1 << exponentBits) - 1
  for (let byte = 0; byte < 256; byte++) {
    const sign = byte & 0x80 ? -1 : 1
    const exponent = (byte >> mantissaBits) & top
    const mantissa = byte & ((1 << mantissaBits) - 1)
    const fraction = mantissa / (1 << mantissaBits)
    if (dtype === 'F8_E4M3' && exponent === top && mantissa === (1 << mantissaBits) - 1) table[byte] = Number.NaN
    else if (dtype === 'F8_E5M2' && exponent === top) table[byte] = mantissa ? Number.NaN : sign * Number.POSITIVE_INFINITY
    else if (exponent === 0) table[byte] = sign * fraction * 2 ** (1 - bias)
    else table[byte] = sign * (1 + fraction) * 2 ** (exponent - bias)
  }
  return table
}
const FP8_TABLES: Partial<Record<Fp8Dtype, Float32Array>> = {}

/** A little-endian tensor's bytes as float32 values (BF16, F16, F32, or fp8 read as it is: its scale is the caller's). */
export function floatsOf(bytes: Uint8Array, dtype: SourceDtype): Float32Array {
  if (dtype === 'F8_E4M3' || dtype === 'F8_E5M2') {
    const table = FP8_TABLES[dtype] ??= fp8Table(dtype)
    // a plain loop: Float32Array.from(bytes, map) first copies the bytes into a JS array, which V8 cannot hold past ~134M
    // elements (a large DiT weight), and that failure is a fatal out-of-memory that ends the whole process
    const out = new Float32Array(bytes.length)
    for (let index = 0; index < bytes.length; index++) out[index] = table[bytes[index]]
    return out
  }
  if (dtype === 'F32') {
    if (bytes.byteLength % 4 !== 0) throw new Error('F32 data is not whole values.')
    return new Float32Array(bytes.slice().buffer)
  }
  if (bytes.byteLength % 2 !== 0) throw new Error(`${dtype} data is not whole values.`)
  const count = bytes.byteLength / 2
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const out = new Float32Array(count)
  if (dtype === 'BF16') {
    const bits = new Uint32Array(out.buffer)
    for (let index = 0; index < count; index++) bits[index] = view.getUint16(index * 2, true) << 16
    return out
  }
  for (let index = 0; index < count; index++) out[index] = halfToFloat(view.getUint16(index * 2, true))
  return out
}

/**
 * Values multiplied out by an fp8 weight's scale, in place: one scale for the whole tensor, or one per row (`scales.length`
 * rows of `values.length / scales.length` values).
 */
export function applyScale(values: Float32Array, scales: Float32Array): void {
  if (scales.length === 1) {
    for (let index = 0; index < values.length; index++) values[index] *= scales[0]
    return
  }
  if (!scales.length || values.length % scales.length !== 0) throw new Error(`${scales.length} scales do not split ${values.length} values into rows.`)
  const cols = values.length / scales.length
  for (let index = 0; index < values.length; index++) values[index] *= scales[Math.floor(index / cols)]
}

/** float32 values as little-endian BF16 bytes, rounded to the nearest even (NaN stays NaN). */
export function bf16Bytes(values: Float32Array): Uint8Array {
  const bits = new Uint32Array(values.buffer, values.byteOffset, values.length)
  const out = new Uint8Array(values.length * 2)
  for (let index = 0; index < values.length; index++) {
    const value = bits[index]
    const half = (value & 0x7fffffff) > 0x7f800000 ? (value >>> 16) | 0x40 : (value + 0x7fff + ((value >>> 16) & 1)) >>> 16
    out[index * 2] = half & 0xff
    out[index * 2 + 1] = (half >>> 8) & 0xff
  }
  return out
}

/** One tensor of a safetensors file, written back to back in the order given. */
export type SafetensorsEntry = { name: string; dtype: string; shape: number[]; byteLength: number }

/**
 * A safetensors header for these tensors, laid out back to back in order: the 8-byte little-endian length, then the JSON
 * (with `__metadata__` when given) padded with spaces to a multiple of 8 so the data starts aligned.
 */
export function safetensorsHeader(entries: readonly SafetensorsEntry[], metadata: Record<string, string> = {}): Uint8Array {
  const header: Record<string, unknown> = {}
  if (Object.keys(metadata).length) header.__metadata__ = metadata
  let offset = 0
  for (const entry of entries) {
    if (entry.name === '__metadata__' || Object.hasOwn(header, entry.name)) throw new Error(`Tensor ${entry.name} appears twice.`)
    header[entry.name] = { dtype: entry.dtype, shape: entry.shape, data_offsets: [offset, offset + entry.byteLength] }
    offset += entry.byteLength
  }
  const json = new TextEncoder().encode(JSON.stringify(header))
  const padded = Math.ceil(json.length / 8) * 8
  const bytes = new Uint8Array(8 + padded).fill(0x20, 8)
  new DataView(bytes.buffer).setBigUint64(0, BigInt(padded), true)
  bytes.set(json, 8)
  return bytes
}
