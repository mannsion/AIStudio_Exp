import { readFile } from 'node:fs/promises'
/**
 * Shared test helpers: synthetic in-memory `RangeReader`s, built either from a fixture under
 * `./fixtures/` (real header shapes, no real weight bytes) or by hand for malformed-input cases.
 * Not a `*.test.ts` file itself, so `bun test` does not pick it up as a suite.
 */

import type { RangeReader } from '../../core/src/ports.ts'

export function memReader(bytes: Uint8Array, name = 'fixture'): RangeReader {
  return {
    name,
    size: bytes.length,
    async read(offset: number, length: number): Promise<Uint8Array> {
      if (offset >= bytes.length) return new Uint8Array(0)
      return bytes.subarray(offset, Math.min(offset + length, bytes.length))
    },
  }
}

// --- safetensors -------------------------------------------------------------------------------

const DTYPE_BYTES: Record<string, number> = {
  F64: 8,
  I64: 8,
  U64: 8,
  F32: 4,
  I32: 4,
  U32: 4,
  F16: 2,
  BF16: 2,
  I16: 2,
  U16: 2,
  I8: 1,
  U8: 1,
  BOOL: 1,
  F8_E4M3: 1,
  F8_E5M2: 1,
}

function shapeProduct(shape: number[]): number {
  return shape.length === 0 ? 1 : shape.reduce((a, b) => a * b, 1)
}

export type FixtureTensor = { name: string; dtype: string; shape: number[] }
export type SafetensorsFixture = {
  sourcePath: string
  format: 'safetensors'
  metadata: Record<string, string>
  tensorCountReal: number
  tensors: FixtureTensor[]
}

/** A byte-accurate safetensors header (8-byte length + JSON) — no tensor data is appended; none
 * of these readers ever read past the header. */
export function buildSafetensorsBytes(fixture: Pick<SafetensorsFixture, 'metadata' | 'tensors'>): Uint8Array {
  const header: Record<string, unknown> = {}
  if (Object.keys(fixture.metadata ?? {}).length > 0) header.__metadata__ = fixture.metadata
  let offset = 0
  for (const t of fixture.tensors) {
    const size = (DTYPE_BYTES[t.dtype] ?? 1) * shapeProduct(t.shape)
    header[t.name] = { dtype: t.dtype, shape: t.shape, data_offsets: [offset, offset + size] }
    offset += size
  }
  const json = new TextEncoder().encode(JSON.stringify(header))
  const buf = new Uint8Array(8 + json.length)
  new DataView(buf.buffer).setBigUint64(0, BigInt(json.length), true)
  buf.set(json, 8)
  return buf
}

export function safetensorsReaderFromFixture(fixture: SafetensorsFixture): RangeReader {
  return memReader(buildSafetensorsBytes(fixture), fixture.sourcePath)
}

export async function loadSafetensorsFixture(slug: string): Promise<SafetensorsFixture> {
  const text = await readFile(new URL(`./fixtures/${slug}.json`, import.meta.url), 'utf8')
  return JSON.parse(text)
}

// --- GGUF ----------------------------------------------------------------------------------

export type FixtureGgufTensor = { name: string; type: number; shape: number[] }
export type GgufFixture = {
  sourcePath: string
  format: 'gguf'
  version: number
  tensorCountReal: number
  kv: Record<string, unknown>
  tensors?: FixtureGgufTensor[]
}

enum VT {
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

class GgufWriter {
  #chunks: Uint8Array[] = []

  u8(v: number): void {
    this.#chunks.push(Uint8Array.of(v & 0xff))
  }
  u32(v: number): void {
    const b = new Uint8Array(4)
    new DataView(b.buffer).setUint32(0, v, true)
    this.#chunks.push(b)
  }
  u64(v: number | bigint): void {
    const b = new Uint8Array(8)
    new DataView(b.buffer).setBigUint64(0, BigInt(v), true)
    this.#chunks.push(b)
  }
  i64(v: number | bigint): void {
    const b = new Uint8Array(8)
    new DataView(b.buffer).setBigInt64(0, BigInt(v), true)
    this.#chunks.push(b)
  }
  f64(v: number): void {
    const b = new Uint8Array(8)
    new DataView(b.buffer).setFloat64(0, v, true)
    this.#chunks.push(b)
  }
  raw(bytes: Uint8Array): void {
    this.#chunks.push(bytes)
  }
  string(s: string): void {
    const enc = new TextEncoder().encode(s)
    this.u64(enc.length)
    this.raw(enc)
  }
  build(): Uint8Array {
    const total = this.#chunks.reduce((a, c) => a + c.length, 0)
    const out = new Uint8Array(total)
    let o = 0
    for (const c of this.#chunks) {
      out.set(c, o)
      o += c.length
    }
    return out
  }
}

function isArraySummary(v: unknown): v is { type: 'array'; length: number } {
  return !!v && typeof v === 'object' && (v as { type?: unknown }).type === 'array' &&
    typeof (v as { length?: unknown }).length === 'number'
}

function inferScalarType(value: unknown): VT {
  if (typeof value === 'boolean') return VT.BOOL
  if (typeof value === 'string') return VT.STRING
  if (typeof value === 'number') return Number.isInteger(value) ? VT.INT64 : VT.FLOAT64
  return VT.STRING
}

function writeScalar(w: GgufWriter, type: VT, value: unknown): void {
  switch (type) {
    case VT.STRING:
      w.string(String(value))
      return
    case VT.BOOL:
      w.u8(value ? 1 : 0)
      return
    case VT.INT64:
      w.i64(Math.trunc(value as number))
      return
    case VT.FLOAT64:
      w.f64(value as number)
      return
    default:
      w.u8(0)
  }
}

/** Writes any kv value, dispatching on an already-summarized `{type:'array',length}` (rebuilt as
 * a dummy same-length array — the reader re-summarizes any array over its threshold regardless of
 * element type, so round-tripping the length alone reproduces the same summary), a real array, or
 * a scalar. */
function writeValue(w: GgufWriter, value: unknown): void {
  if (isArraySummary(value)) {
    w.u32(VT.ARRAY)
    w.u32(VT.UINT8)
    w.u64(value.length)
    w.raw(new Uint8Array(value.length))
    return
  }
  if (Array.isArray(value)) {
    w.u32(VT.ARRAY)
    const elemType = value.length === 0 ? VT.UINT8 : inferScalarType(value[0])
    w.u32(elemType)
    w.u64(value.length)
    for (const v of value) writeScalar(w, elemType, v)
    return
  }
  const t = inferScalarType(value)
  w.u32(t)
  writeScalar(w, t, value)
}

export function buildGgufBytes(
  fixture: { version: number; kv: Record<string, unknown>; tensors?: FixtureGgufTensor[] },
): Uint8Array {
  const w = new GgufWriter()
  w.raw(new TextEncoder().encode('GGUF'))
  w.u32(fixture.version)
  const tensors = fixture.tensors ?? []
  w.u64(tensors.length)
  const kvEntries = Object.entries(fixture.kv ?? {})
  w.u64(kvEntries.length)
  for (const [key, value] of kvEntries) {
    w.string(key)
    writeValue(w, value)
  }
  for (const t of tensors) {
    w.string(t.name)
    w.u32(t.shape.length)
    for (const d of t.shape) w.u64(d)
    w.u32(t.type)
    w.u64(0) // tensor data offset — never read by anything in this package
  }
  return w.build()
}

export function ggufReaderFromFixture(fixture: GgufFixture): RangeReader {
  return memReader(buildGgufBytes(fixture), fixture.sourcePath)
}

export async function loadGgufFixture(slug: string): Promise<GgufFixture> {
  const text = await readFile(new URL(`./fixtures/${slug}.json`, import.meta.url), 'utf8')
  return JSON.parse(text)
}
