import { normalizeKey } from './architectures'

/**
 * Reading a safetensors header as a model: quantized layers carry side tensors (`.comfy_quant`, `.weight_scale`…) that are not
 * weights of their own, so they fold into their layer. Two sources can be merged when their logical tensors agree.
 */

export type RawTensor = { name: string; dtype: string; shape: number[] }
export type LogicalTensor = { shape: number[] | null; dtype: string; quantized: string | null }

/** Suffixes of the tensors that only describe a quantized layer. */
const SIDECARS = ['.comfy_quant', '.weight_scale_2', '.weight_scale', '.input_scale', '.scale_weight', '.scale_input'] as const
const FP8 = new Set(['F8_E4M3', 'F8_E5M2', 'F8_E4M3FN', 'F8_E8M0'])

const sidecarOf = (name: string): { layer: string; kind: (typeof SIDECARS)[number] } | null => {
  for (const kind of SIDECARS) if (name.endsWith(kind)) return { layer: name.slice(0, -kind.length), kind }
  return null
}

/**
 * The tensors a merge sees: key without the component's prefix, side tensors folded into their `.weight`. A quantized layer
 * keeps the weight's dtype and shape (4-bit packs halve the last dimension, so their shape is unknown: null) and names its
 * layout: `int8-convrot` (INT8 with a scale; Weightroom's INT8 files are ConvRot), `fp8-scaled`, `fp8` (cast, no scales),
 * `nvfp4`/`fp4` (packed 4-bit).
 */
export function logicalTensors(tensors: readonly RawTensor[], strip: readonly string[]): Map<string, LogicalTensor> {
  const side = new Map<string, Set<string>>()
  for (const tensor of tensors) {
    const found = sidecarOf(normalizeKey(tensor.name, strip))
    if (!found) continue
    const layer = `${found.layer}.weight`
    if (!side.has(layer)) side.set(layer, new Set())
    side.get(layer)!.add(found.kind)
  }
  const result = new Map<string, LogicalTensor>()
  for (const tensor of tensors) {
    const key = normalizeKey(tensor.name, strip)
    if (key === 'scaled_fp8' || sidecarOf(key)) continue
    const marks = side.get(key)
    const dtype = tensor.dtype.toUpperCase()
    let quantized: string | null = null
    let shape: number[] | null = tensor.shape
    if (marks) {
      if (dtype === 'I8') quantized = 'int8-convrot'
      else if (FP8.has(dtype)) quantized = 'fp8-scaled'
      else if (dtype === 'U8') { quantized = marks.has('.weight_scale_2') ? 'nvfp4' : 'fp4'; shape = null }
      else quantized = 'fp8-scaled'
    } else if (FP8.has(dtype) && tensor.shape.length >= 2) quantized = 'fp8'
    result.set(key, { shape, dtype: tensor.dtype, quantized })
  }
  return result
}

/** The layout most of a file's quantized layers use, or null for a plain file. */
export function quantizedLayout(tensors: readonly RawTensor[]): string | null {
  const counts = new Map<string, number>()
  for (const entry of logicalTensors(tensors, []).values()) if (entry.quantized) counts.set(entry.quantized, (counts.get(entry.quantized) ?? 0) + 1)
  let best: string | null = null
  let most = 0
  for (const [layout, count] of counts) if (count > most) { most = count; best = layout }
  return best
}

export type SourceComparison = { ok: boolean; missing: number; extra: number; mismatched: number; examples: string[] }

const sameShape = (a: number[] | null, b: number[] | null) => a === null || b === null || (a.length === b.length && a.every((size, at) => size === b[at]))

/**
 * Whether `other` can be merged with `base`: every key of the base must be there with the same shape. Keys only `other` has are
 * ignored by the merge (counted as extra). A packed layer of unknown shape matches any.
 */
export function compareSources(base: ReadonlyMap<string, LogicalTensor>, other: ReadonlyMap<string, LogicalTensor>): SourceComparison {
  let missing = 0
  let extra = 0
  let mismatched = 0
  const examples: string[] = []
  const note = (text: string) => { if (examples.length < 5) examples.push(text) }
  for (const [key, entry] of base) {
    const match = other.get(key)
    if (!match) { missing++; note(`missing ${key}`); continue }
    if (!sameShape(entry.shape, match.shape)) { mismatched++; note(`${key}: ${entry.shape?.join('×')} against ${match.shape?.join('×')}`) }
  }
  for (const key of other.keys()) if (!base.has(key)) { extra++; if (extra <= 2) note(`extra ${key}`) }
  return { ok: missing === 0 && mismatched === 0, missing, extra, mismatched, examples }
}
