/**
 * `inspect()`: reads a file's header (safetensors JSON or GGUF KV) and returns everything
 * docs/compatibility.md §4 says a header can tell you — precision (from tensor dtypes, weighted
 * by parameter count), parameter count, and kind/family/variant **claims** (not a resolved
 * answer: that merge happens in `core`'s `classify()`, alongside path/Civitai/HF claims).
 */

import type { RangeReader } from '../../core/src/ports.ts'
import type { Claim, Format, Kind, LoraVariant, Precision } from '../../core/src/types.ts'
import type { Inspection } from '../../core/src/ports.ts'
import { readSafetensorsHeader } from './safetensors.ts'
import { readGgufMetadata } from './gguf.ts'
import {
  claimsFromGgufArchitecture,
  claimsFromSafetensorsMetadata,
  claimsFromTensorSignatures,
  GGML_TENSOR_TYPE_LABEL,
  GGUF_FILE_TYPE_LABEL,
  isSidecarTensor,
  normalizeSafetensorsDtype,
  predictionFromTensors,
  type TensorEntry,
} from './signatures.ts'

function pickTop(claims: Claim[]): Claim | null {
  let best: Claim | null = null
  for (const c of claims) if (!best || c.weight > best.weight) best = c
  return best
}

function shapeProduct(shape: number[]): number {
  return shape.length === 0 ? 1 : shape.reduce((a, b) => a * b, 1)
}

/** Sidecar tensors that are bookkeeping, not real weights — excluded from the parameter/dtype shares. */
/**
 * Weighted-by-parameter-count dtype shares from a safetensors header. Detects ComfyUI "scaled
 * fp8" via the `scale_weight`/`scale_input` sidecar tensors and the standalone `scaled_fp8`
 * marker tensor (both confirmed real: `checkpoints/qwen-edit/qwnImageEdit_v16Fp8Scaled
 * .safetensors`), and bitsandbytes NF4 via the `<tensor>.quant_state.bitsandbytes__nf4` sidecar
 * (confirmed real: `checkpoints/chroma/cocoamixChroma_v08_diffusers-chroma-transformer_bnb4-nf4
 * .safetensors` — the base weight is `U8` with shape `[N, 1]`; this reader does not attempt the
 * 2-values-per-byte unpack math, just labels it `nf4`).
 */
function precisionFromSafetensors(tensors: TensorEntry[]): Precision | null {
  if (tensors.length === 0) return null

  const scaled = tensors.some((t) => t.name === 'scaled_fp8' || t.name.endsWith('.scale_weight') || t.name.endsWith('.scale_input'))
  const nf4Bases = new Set(
    tensors
      .filter((t) => t.name.endsWith('.quant_state.bitsandbytes__nf4'))
      .map((t) => t.name.slice(0, -'.quant_state.bitsandbytes__nf4'.length)),
  )

  const byLabel: Record<string, number> = {}
  let total = 0
  for (const t of tensors) {
    if (isSidecarTensor(t.name)) continue
    const n = shapeProduct(t.shape ?? [])
    total += n
    const label = nf4Bases.has(t.name) ? 'nf4' : normalizeSafetensorsDtype(t.dtype ?? 'UNKNOWN')
    byLabel[label] = (byLabel[label] ?? 0) + n
  }
  if (total === 0) return { dominant: null, shares: {}, mixed: false, ...(scaled ? { scaled: true } : {}) }

  const shares: Record<string, number> = {}
  for (const [label, n] of Object.entries(byLabel)) shares[label] = n / total
  const dominant = Object.entries(shares).sort((a, b) => b[1] - a[1])[0][0]
  const mixed = Object.keys(shares).length > 1

  const precision: Precision = { dominant, shares, mixed }
  if (scaled) precision.scaled = true
  if (dominant === 'nf4') precision.quantization = 'nf4'
  return precision
}

function parametersFromSafetensors(tensors: TensorEntry[]): number | null {
  const real = tensors.filter((t) => !isSidecarTensor(t.name))
  if (real.length === 0) return null
  return real.reduce((sum, t) => sum + shapeProduct(t.shape ?? []), 0)
}

async function inspectSafetensors(reader: RangeReader, signal: AbortSignal | undefined): Promise<Inspection> {
  const header = await readSafetensorsHeader(reader, signal)
  const claims: Claim[] = [
    ...claimsFromTensorSignatures(header.tensors, header.metadata),
    ...claimsFromSafetensorsMetadata(header.metadata),
  ]

  const kindClaim = pickTop(claims.filter((c) => c.attr === 'kind'))
  const variantClaim = pickTop(claims.filter((c) => c.attr === 'variant'))

  return {
    format: 'safetensors' as Format,
    precision: precisionFromSafetensors(header.tensors),
    parameters: parametersFromSafetensors(header.tensors),
    ...(kindClaim ? { kind: kindClaim.value as Kind } : {}),
    ...(variantClaim ? { variant: variantClaim.value as LoraVariant } : {}),
    claims,
    prediction: predictionFromTensors(header.tensors),
    safetensors: {
      tensorCount: header.tensors.length,
      metadata: header.metadata,
      keySample: header.tensors.slice(0, 32).map((t) => t.name),
    },
  }
}

function precisionFromGguf(
  tensors: { name: string; type: number; shape: number[] }[] | undefined,
  fileTypeLabel: string | undefined,
): Precision | null {
  if (!tensors || tensors.length === 0) {
    return fileTypeLabel ? { dominant: fileTypeLabel.toLowerCase(), shares: { [fileTypeLabel.toLowerCase()]: 1 }, mixed: false } : null
  }
  const byLabel: Record<string, number> = {}
  let total = 0
  for (const t of tensors) {
    const n = shapeProduct(t.shape)
    total += n
    const label = GGML_TENSOR_TYPE_LABEL[t.type] ?? `ggml:${t.type}`
    byLabel[label] = (byLabel[label] ?? 0) + n
  }
  if (total === 0) return null
  const shares: Record<string, number> = {}
  for (const [label, n] of Object.entries(byLabel)) shares[label] = n / total
  const dominant = Object.entries(shares).sort((a, b) => b[1] - a[1])[0][0]
  const mixed = Object.keys(shares).length > 1
  const quantization = fileTypeLabel ?? dominant
  return { dominant, shares, mixed, quantization }
}

function parametersFromGguf(tensors: { shape: number[] }[] | undefined): number | null {
  if (!tensors || tensors.length === 0) return null
  return tensors.reduce((sum, t) => sum + shapeProduct(t.shape), 0)
}

async function inspectGguf(reader: RangeReader, signal: AbortSignal | undefined): Promise<Inspection> {
  const meta = await readGgufMetadata(reader, signal)
  const architecture = typeof meta.kv['general.architecture'] === 'string' ? meta.kv['general.architecture'] as string : undefined
  // A ComfyUI-GGUF quant keeps its model's own tensor names, so the safetensors signatures read it too: a quantized
  // Krea 2 DiT is a krea2 diffusion model whatever its header's general.architecture says (Muse V4.0 Q2_K says
  // qwen_image) or its source calls it. GGUF lists dims innermost first; the signatures read PyTorch's order.
  const tensors: TensorEntry[] = (meta.tensors ?? []).map((t) => ({ name: t.name, shape: [...t.shape].reverse() }))
  const claims: Claim[] = [...(architecture ? claimsFromGgufArchitecture(architecture) : []), ...claimsFromTensorSignatures(tensors)]

  const kindClaim = pickTop(claims.filter((c) => c.attr === 'kind'))

  const fileTypeRaw = meta.kv['general.file_type']
  const fileTypeNum = typeof fileTypeRaw === 'number' ? fileTypeRaw : undefined
  const fileTypeLabel = fileTypeNum != null ? GGUF_FILE_TYPE_LABEL[fileTypeNum] : undefined

  const basename = typeof meta.kv['general.basename'] === 'string' ? meta.kv['general.basename'] as string : undefined
  const name = typeof meta.kv['general.name'] === 'string' ? meta.kv['general.name'] as string : undefined
  const sizeLabel = typeof meta.kv['general.size_label'] === 'string' ? meta.kv['general.size_label'] as string : undefined
  const contextLength = architecture && typeof meta.kv[`${architecture}.context_length`] === 'number'
    ? meta.kv[`${architecture}.context_length`] as number
    : undefined

  return {
    format: 'gguf' as Format,
    precision: precisionFromGguf(meta.tensors, fileTypeLabel),
    parameters: parametersFromGguf(meta.tensors),
    ...(kindClaim ? { kind: kindClaim.value as Kind } : {}),
    claims,
    gguf: {
      ...(architecture ? { architecture } : {}),
      ...(basename ? { basename } : {}),
      ...(name ? { name } : {}),
      ...(sizeLabel ? { sizeLabel } : {}),
      ...(fileTypeLabel ? { fileType: fileTypeLabel } : {}),
      ...(contextLength != null ? { contextLength } : {}),
      ...((fileTypeLabel ?? undefined) ? { quantization: fileTypeLabel } : {}),
    },
  }
}

export async function inspect(reader: RangeReader, signal?: AbortSignal): Promise<Inspection> {
  const magicBytes = await reader.read(0, 4, signal)
  const magic = new TextDecoder().decode(magicBytes)
  if (magic === 'GGUF') return inspectGguf(reader, signal)
  return inspectSafetensors(reader, signal)
}
