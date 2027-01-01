import type { MergeOutput } from '../../contracts/merge'
import type { LogicalTensor } from './compat'

/** How much RAM a merged candidate takes, before it is merged. */

const BYTES: Record<MergeOutput['dtype'], number> = { bf16: 2, fp16: 2, fp32: 4 }

const elements = (shape: number[] | null) => (shape ? shape.reduce((total, size) => total * size, 1) : 0)

/**
 * The bytes of a merged component held in RAM: every tensor at `dtype`, except the layers matching `previewLayers` (regexes on
 * the key without `.weight`), which INT8 ConvRot holds at one byte a weight plus a scale per 256-weight group. Packed layers of
 * unknown shape count nothing.
 */
export function estimateBytes(logical: ReadonlyMap<string, LogicalTensor>, dtype: MergeOutput['dtype'], previewLayers: readonly string[] | null): number {
  const matchers = (previewLayers ?? []).map((pattern) => new RegExp(pattern))
  let total = 0
  for (const [key, entry] of logical) {
    const count = elements(entry.shape)
    const layer = key.endsWith('.weight') ? key.slice(0, -'.weight'.length) : key
    const quantize = entry.shape !== null && entry.shape.length >= 2 && matchers.some((matcher) => matcher.test(layer))
    total += quantize ? count + Math.ceil(count / 256) * 4 : count * BYTES[dtype]
  }
  return total
}

/** 12.3 GB, 840 MB (1024-based). */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let value = bytes
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) { value /= 1024; unit++ }
  return `${value >= 100 || unit === 0 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`
}
