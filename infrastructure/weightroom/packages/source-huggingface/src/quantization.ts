/**
 * What file names say about quantization — GGUF quant types (llama.cpp's naming, `Q4_K_M`,
 * `IQ3_XXS`, unsloth's `UD-Q4_K_XL`, …) and precision tokens in safetensors names (`bf16`,
 * `fp8_e4m3fn`, `int8`, …). Naming conventions shared by every model, never model names; a hint
 * until a header is read (formats/ reads the real `general.file_type` and tensor dtypes).
 */

const SPLIT_SUFFIX = /-\d{5}-of-\d{5}$/i
const GGUF_QUANT = /(?:^|[-_.])((?:UD-)?(?:I?Q[1-8](?:_[0-9])?(?:_K)?(?:_(?:XXS|XS|S|M|L|XL|NL))?|TQ[12]_0|MXFP4(?:_MOE)?|BF16|F16|F32))(?=[-_.]|$)/i
const NAME_PRECISION =
  /(?:^|[-_.])(bf16|fp16|fp32|f16|fp8(?:_e4m3fn(?:_scaled)?|_e5m2|_scaled)?|int8|int4|nf4|nvfp4|mxfp4|fp4|w4a8|w4a16|w8a8)(?=[-_.]|$)/i
const PROJECTOR = /^mmproj/i

export function nameOf(path: string): string {
  const slash = path.lastIndexOf('/')
  return slash === -1 ? path : path.slice(slash + 1)
}

export function dirOf(path: string): string {
  const slash = path.lastIndexOf('/')
  return slash === -1 ? '' : path.slice(0, slash + 1)
}

/** A GGUF file's name without the extension and the `-00001-of-00003` split suffix. */
export function ggufStem(path: string): string {
  return nameOf(path).replace(/\.gguf$/i, '').replace(SPLIT_SUFFIX, '')
}

/** The quant type a GGUF file name carries ('Q4_K_M', 'UD-IQ1_M', 'BF16'), upper-case; null when it names none. */
export function ggufQuantization(path: string): string | null {
  const match = ggufStem(path).match(GGUF_QUANT)
  return match ? match[1].toUpperCase() : null
}

/** A multimodal projector (`mmproj-*.gguf`) — a companion of the model, not a quant of it. */
export function isProjector(path: string): boolean {
  return PROJECTOR.test(nameOf(path))
}

/** Bits per weight a quant label stands for (IQ1 → 1, Q4_K_M → 4, BF16 → 16), for ordering; unknown last. */
export function quantBits(label: string): number {
  const match = label.match(/(?:I?Q|TQ|FP|F)(\d+)/i)
  return match ? Number(match[1]) : Number.POSITIVE_INFINITY
}

/** Fewest bits first, then by name. */
export function compareQuantizations(a: string, b: string): number {
  return quantBits(a) - quantBits(b) || a.localeCompare(b)
}

/** The precision a weights file name states ('bf16', 'fp8_e4m3fn', 'int8'), lower-case; null when it states none. */
export function namePrecision(path: string): string | null {
  const match = nameOf(path).replace(/\.[a-z0-9]+$/i, '').match(NAME_PRECISION)
  return match ? match[1].toLowerCase() : null
}

export type GgufGroup = {
  /** folder + stem: one quant of one model, all its split parts */
  key: string
  /** what it is a quant of: the stem without the quant type ('Qwen3.8-Flash-Next', 'mtp-Qwen3.8-Flash-Next') */
  model: string
  quantization: string | null
  files: string[]
  size: number | null
}

/** GGUF weight files (projectors excluded) grouped into quants: split parts together, sorted. */
export function ggufGroups(entries: readonly { path: string; size: number | null }[]): GgufGroup[] {
  const groups = new Map<string, GgufGroup>()
  for (const entry of entries) {
    if (!entry.path.toLowerCase().endsWith('.gguf') || isProjector(entry.path)) continue
    const stem = ggufStem(entry.path)
    const key = dirOf(entry.path) + stem
    let group = groups.get(key)
    if (!group) {
      const quantization = ggufQuantization(entry.path)
      const model = quantization ? stem.replace(new RegExp(`[-_.]?${quantization.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`, 'i'), '') || stem : stem
      group = { key, model, quantization, files: [], size: 0 }
      groups.set(key, group)
    }
    group.files.push(entry.path)
    group.size = group.size === null || entry.size === null ? null : group.size + entry.size
  }
  for (const group of groups.values()) group.files.sort()
  return [...groups.values()]
}

/** The model a GGUF repo is mostly about: the one offered in the most quants (ties: the larger total). */
export function mainGgufModel(groups: readonly GgufGroup[]): string | null {
  const byModel = new Map<string, { count: number; size: number }>()
  for (const group of groups) {
    const current = byModel.get(group.model) ?? { count: 0, size: 0 }
    byModel.set(group.model, { count: current.count + 1, size: current.size + (group.size ?? 0) })
  }
  let best: [string, { count: number; size: number }] | null = null
  for (const entry of byModel) {
    if (!best || entry[1].count > best[1].count || (entry[1].count === best[1].count && entry[1].size > best[1].size)) best = entry
  }
  return best?.[0] ?? null
}
