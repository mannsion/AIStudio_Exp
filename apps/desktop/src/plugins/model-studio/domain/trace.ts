import type { ComponentRef, TraceArray, TraceHeader } from '../contracts/types'

/**
 * Reading a trace file (contracts/types.ts TraceHeader): little-endian f16 arrays are decoded once to f32 and read through
 * index helpers. Pure and browser-safe.
 */

export type TraceData = { name: TraceArray['name']; shape: number[]; data: Float32Array }
export type Trace = {
  header: TraceHeader
  push: TraceData | null
  inside: TraceData | null
  outside: TraceData | null
  spatial: TraceData | null
}

/** One f16 (as its 16 bits) to a number. */
export function f16ToF32(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1
  const exponent = (bits >> 10) & 0x1f
  const fraction = bits & 0x3ff
  if (exponent === 0) return sign * fraction * 2 ** -24
  if (exponent === 31) return fraction ? NaN : sign * Infinity
  return sign * (1 + fraction / 1024) * 2 ** (exponent - 15)
}

/** A number to the nearest f16 bits (round to nearest even), used by tests and writers. */
export function f32ToF16(value: number): number {
  if (Number.isNaN(value)) return 0x7e00
  const sign = value < 0 || Object.is(value, -0) ? 0x8000 : 0
  const abs = Math.abs(value)
  if (abs === Infinity || abs >= 65520) return sign | 0x7c00
  if (abs < 2 ** -24 / 2) return sign
  if (abs < 2 ** -14) return sign | Math.round(abs / 2 ** -24)
  const exponent = Math.floor(Math.log2(abs))
  const scaled = Math.round((abs / 2 ** exponent - 1) * 1024)
  return scaled === 1024 ? sign | ((exponent + 16) << 10) : sign | ((exponent + 15) << 10) | scaled
}

const sizeOf = (shape: readonly number[]) => shape.reduce((product, n) => product * n, 1)

/** Decodes every array of the header out of the file's bytes (a short file throws). */
export function decodeTrace(header: TraceHeader, bytes: Uint8Array): Trace {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const out: Trace = { header, push: null, inside: null, outside: null, spatial: null }
  for (const array of header.arrays) {
    const length = sizeOf(array.shape)
    if (array.offset < 0 || array.offset + length * 2 > bytes.byteLength) throw new Error(`Trace array ${array.name} runs past the end of the file.`)
    const data = new Float32Array(length)
    for (let i = 0; i < length; i++) data[i] = f16ToF32(view.getUint16(array.offset + i * 2, true))
    out[array.name] = { name: array.name, shape: array.shape, data }
  }
  return out
}

/** `<block>.<module>`, or `global.<module>`. */
export const moduleKey = (block: number | 'global', module: string) => `${block}.${module}`

/** The flat module index of a key in LoRA `l`, or -1. */
export function moduleIndex(header: TraceHeader, l: number, key: string): number {
  return header.loras[l]?.modules.findIndex((module) => moduleKey(module.block, module.name) === key) ?? -1
}

/** The key of a module of LoRA `l` by index. */
export function moduleKeyAt(header: TraceHeader, l: number, m: number): string {
  const module = header.loras[l].modules[m]
  return moduleKey(module.block, module.name)
}

const need = (array: TraceData | null, name: string): TraceData => {
  if (!array) throw new Error(`The trace has no ${name} array.`)
  return array
}

/** Relative push of the whole LoRA `l`, module `m`, at `step`. */
export function push(trace: Trace, l: number, m: number, step: number): number {
  const { shape, data } = need(trace.push, 'push')
  return data[(l * shape[1] + m) * shape[2] + step]
}

/** Push of component `k` inside feature `feature`'s mask (per masked token) in step bucket `bucket`. */
export function inside(trace: Trace, l: number, m: number, k: number, bucket: number, feature: number): number {
  const { shape, data } = need(trace.inside, 'inside')
  return data[((((l * shape[1] + m) * shape[2] + k) * shape[3]) + bucket) * shape[4] + feature]
}

/** Push of component `k` outside every mask (per token) in step bucket `bucket`. */
export function outside(trace: Trace, l: number, m: number, k: number, bucket: number): number {
  const { shape, data } = need(trace.outside, 'outside')
  return data[(((l * shape[1] + m) * shape[2] + k) * shape[3]) + bucket]
}

/** The block's push on the image grid for a bucket: a gy*gx view in row-major order. */
export function spatial(trace: Trace, l: number, block: number, bucket: number): Float32Array {
  const { shape, data } = need(trace.spatial, 'spatial')
  const cells = shape[3] * shape[4]
  const start = ((l * shape[1] + block) * shape[2] + bucket) * cells
  return data.subarray(start, start + cells)
}

/** The steps a bucket covers: from its start up to the next bucket's start (or the end). */
export function bucketSteps(header: TraceHeader, bucket: number): [number, number] {
  return [header.buckets[bucket], bucket + 1 < header.buckets.length ? header.buckets[bucket + 1] : header.steps]
}

/** A component in text (`sha256:block.module:k`) and back; hunts key their samples by it. */
export const componentKey = (ref: ComponentRef) => `${ref.sha256}:${moduleKey(ref.block, ref.module)}:${ref.k}`

export function parseComponentKey(key: string): ComponentRef {
  const last = key.lastIndexOf(':')
  const first = key.indexOf(':')
  const sha256 = key.slice(0, first)
  const module = key.slice(first + 1, last)
  const dot = module.indexOf('.')
  const block = module.slice(0, dot)
  return { sha256, block: block === 'global' ? 'global' : Number(block), module: module.slice(dot + 1), k: Number(key.slice(last + 1)) }
}
