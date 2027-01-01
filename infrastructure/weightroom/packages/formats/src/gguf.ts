/**
 * GGUF metadata: magic `"GGUF"`, `version` (u32, 2 or 3 supported), `tensor_count` and
 * `kv_count` (u64), then that many KV pairs, then that many tensor-info records. Everything is
 * flat and sequential — there is no index to jump to the end of a large value, so reading past a
 * huge tokenizer array still means walking its bytes. What this reader bounds is *how* it reads
 * them: a growing in-memory buffer filled by ranged reads that start at `FIRST_READ` and double
 * each time (a remote preflight pays one HTTP round trip per read, and a tokenizer-heavy header
 * of ~10 MB then takes four reads instead of hundreds), never one unbounded read, capped at
 * `MAX_HEADER_BYTES` total — and *what it keeps*: a large array's
 * elements are never materialized, only `{ type: 'array', length }` (per the brief: "large arrays
 * (tokenizer tokens/scores/merges) must be summarized"). Small arrays (≤ `MAX_ARRAY_VALUES`
 * elements) are kept as real values since they're cheap and sometimes meaningful
 * (`tokenizer.chat_template` splits, rope dimension lists, …).
 */

import type { RangeReader } from '../../core/src/ports.ts'

const FIRST_READ = 1024 * 1024
const MAX_HEADER_BYTES = 64 * 1024 * 1024
const MAX_ARRAY_VALUES = 64
const MAX_STRING_BYTES = 1 * 1024 * 1024

enum GgufValueType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

const SCALAR_SIZE: Partial<Record<GgufValueType, number>> = {
  [GgufValueType.UINT8]: 1,
  [GgufValueType.INT8]: 1,
  [GgufValueType.UINT16]: 2,
  [GgufValueType.INT16]: 2,
  [GgufValueType.UINT32]: 4,
  [GgufValueType.INT32]: 4,
  [GgufValueType.FLOAT32]: 4,
  [GgufValueType.BOOL]: 1,
  [GgufValueType.UINT64]: 8,
  [GgufValueType.INT64]: 8,
  [GgufValueType.FLOAT64]: 8,
}

export type GgufArraySummary = { type: 'array'; length: number }

export type GgufMetadata = {
  version: number
  tensorCount: number
  kv: Record<string, unknown>
  tensors?: { name: string; type: number; shape: number[] }[]
}

/** A growing buffer filled by bounded ranged reads, with a cursor for sequential GGUF parsing. */
class GgufCursor {
  #buf = new Uint8Array(0)
  #view = new DataView(this.#buf.buffer)
  #next = FIRST_READ
  offset = 0

  constructor(private reader: RangeReader, private signal: AbortSignal | undefined) {}

  async #ensure(nBytes: number): Promise<void> {
    const need = this.offset + nBytes
    if (need > MAX_HEADER_BYTES) throw new Error(`GGUF header exceeds the maximum of ${MAX_HEADER_BYTES} bytes`)
    while (this.#buf.length < need) {
      const want = Math.min(Math.max(this.#next, need - this.#buf.length), MAX_HEADER_BYTES - this.#buf.length)
      this.#next *= 2
      const chunk = await this.reader.read(this.#buf.length, want, this.signal)
      if (chunk.length === 0) break
      const merged = new Uint8Array(this.#buf.length + chunk.length)
      merged.set(this.#buf, 0)
      merged.set(chunk, this.#buf.length)
      this.#buf = merged
      this.#view = new DataView(this.#buf.buffer)
      if (chunk.length < want) break // short read: likely EOF: let the length check below report truncation
    }
    if (this.#buf.length < need) throw new Error('truncated GGUF file: unexpected end of data')
  }

  async u8(): Promise<number> {
    await this.#ensure(1)
    const v = this.#view.getUint8(this.offset)
    this.offset += 1
    return v
  }

  async u32(): Promise<number> {
    await this.#ensure(4)
    const v = this.#view.getUint32(this.offset, true)
    this.offset += 4
    return v
  }

  async i32(): Promise<number> {
    await this.#ensure(4)
    const v = this.#view.getInt32(this.offset, true)
    this.offset += 4
    return v
  }

  async f32(): Promise<number> {
    await this.#ensure(4)
    const v = this.#view.getFloat32(this.offset, true)
    this.offset += 4
    return v
  }

  async f64(): Promise<number> {
    await this.#ensure(8)
    const v = this.#view.getFloat64(this.offset, true)
    this.offset += 8
    return v
  }

  async u64(): Promise<bigint> {
    await this.#ensure(8)
    const v = this.#view.getBigUint64(this.offset, true)
    this.offset += 8
    return v
  }

  async i64(): Promise<bigint> {
    await this.#ensure(8)
    const v = this.#view.getBigInt64(this.offset, true)
    this.offset += 8
    return v
  }

  async u16(): Promise<number> {
    await this.#ensure(2)
    const v = this.#view.getUint16(this.offset, true)
    this.offset += 2
    return v
  }

  async i16(): Promise<number> {
    await this.#ensure(2)
    const v = this.#view.getInt16(this.offset, true)
    this.offset += 2
    return v
  }

  /** u64 length prefix + that many UTF-8 bytes (decoded only if under `MAX_STRING_BYTES`). */
  async string(): Promise<string> {
    const lenBig = await this.u64()
    if (lenBig < 0n || lenBig > BigInt(MAX_STRING_BYTES)) {
      // still a valid GGUF string, just absurdly long for a key/value in practice — skip its bytes
      await this.skip(Number(lenBig))
      return ''
    }
    const len = Number(lenBig)
    await this.#ensure(len)
    const bytes = this.#buf.subarray(this.offset, this.offset + len)
    this.offset += len
    return new TextDecoder('utf-8', { fatal: false }).decode(bytes)
  }

  async skip(nBytes: number): Promise<void> {
    await this.#ensure(nBytes)
    this.offset += nBytes
  }
}

async function readScalar(cursor: GgufCursor, type: GgufValueType): Promise<unknown> {
  switch (type) {
    case GgufValueType.UINT8:
      return await cursor.u8()
    case GgufValueType.INT8: {
      const v = await cursor.u8()
      return v > 127 ? v - 256 : v
    }
    case GgufValueType.BOOL:
      return (await cursor.u8()) !== 0
    case GgufValueType.UINT16:
      return await cursor.u16()
    case GgufValueType.INT16:
      return await cursor.i16()
    case GgufValueType.UINT32:
      return await cursor.u32()
    case GgufValueType.INT32:
      return await cursor.i32()
    case GgufValueType.FLOAT32:
      return await cursor.f32()
    case GgufValueType.UINT64: {
      const v = await cursor.u64()
      return v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v
    }
    case GgufValueType.INT64: {
      const v = await cursor.i64()
      return v >= BigInt(Number.MIN_SAFE_INTEGER) && v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v
    }
    case GgufValueType.FLOAT64:
      return await cursor.f64()
    case GgufValueType.STRING:
      return await cursor.string()
    default:
      throw new Error(`unsupported GGUF scalar value type: ${type}`)
  }
}

async function readValue(cursor: GgufCursor, type: GgufValueType): Promise<unknown> {
  if (type === GgufValueType.ARRAY) {
    const elemType = await cursor.u32() as GgufValueType
    const lengthBig = await cursor.u64()
    const length = lengthBig <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(lengthBig) : Number.MAX_SAFE_INTEGER

    if (length > MAX_ARRAY_VALUES) {
      // skip the bytes (we must — there is no way to jump past them) without materializing values
      const scalarSize = SCALAR_SIZE[elemType]
      if (scalarSize != null) {
        await cursor.skip(scalarSize * length)
      } else if (elemType === GgufValueType.STRING) {
        for (let i = 0; i < length; i++) await cursor.string()
      } else if (elemType === GgufValueType.ARRAY) {
        for (let i = 0; i < length; i++) await readValue(cursor, GgufValueType.ARRAY)
      }
      const summary: GgufArraySummary = { type: 'array', length }
      return summary
    }

    const values: unknown[] = []
    for (let i = 0; i < length; i++) values.push(await readValue(cursor, elemType))
    return values
  }
  return await readScalar(cursor, type)
}

export async function readGgufMetadata(reader: RangeReader, signal?: AbortSignal): Promise<GgufMetadata> {
  const cursor = new GgufCursor(reader, signal)

  const magicBytes: number[] = []
  for (let i = 0; i < 4; i++) magicBytes.push(await cursor.u8())
  const magic = String.fromCharCode(...magicBytes)
  if (magic !== 'GGUF') throw new Error(`not a GGUF file: bad magic ${JSON.stringify(magic)}`)

  const version = await cursor.u32()
  if (version !== 2 && version !== 3) throw new Error(`unsupported GGUF version: ${version} (only v2 and v3 are supported)`)

  const tensorCountBig = await cursor.u64()
  const kvCountBig = await cursor.u64()
  if (tensorCountBig < 0n || kvCountBig < 0n) throw new Error('invalid GGUF header: negative count')
  const tensorCount = tensorCountBig <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(tensorCountBig) : Number.MAX_SAFE_INTEGER
  const kvCount = kvCountBig <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(kvCountBig) : Number.MAX_SAFE_INTEGER

  const kv: Record<string, unknown> = {}
  for (let i = 0; i < kvCount; i++) {
    const key = await cursor.string()
    const valueType = await cursor.u32() as GgufValueType
    kv[key] = await readValue(cursor, valueType)
  }

  let tensors: { name: string; type: number; shape: number[] }[] | undefined
  try {
    tensors = []
    for (let i = 0; i < tensorCount; i++) {
      const name = await cursor.string()
      const nDims = await cursor.u32()
      if (nDims > 8) throw new Error(`implausible GGUF tensor rank: ${nDims}`)
      const shape: number[] = []
      for (let d = 0; d < nDims; d++) {
        const dim = await cursor.u64()
        shape.push(dim <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(dim) : Number.MAX_SAFE_INTEGER)
      }
      const type = await cursor.u32()
      await cursor.u64() // tensor data offset — not needed, we never read tensor data
      tensors.push({ name, type, shape })
    }
  } catch {
    // tensor infos are optional (per the contract); a truncated or oddly-aligned tensor-info
    // section should not fail metadata extraction when the KV section parsed cleanly
    tensors = undefined
  }

  return { version, tensorCount, kv, tensors }
}
