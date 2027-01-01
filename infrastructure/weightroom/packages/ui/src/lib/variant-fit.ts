import { classify } from '../../../core/src/classify.ts'
import { claimsFromPath } from '../../../core/src/path-claims.ts'
import { fitsFor } from '../../../core/src/targets.ts'
import type { Claim, FileVariant, Fit, Kind, Target } from '../../../core/src/types.ts'

/** The weights file a variant is named by (its first safetensors/GGUF file, else its first file). */
function mainPath(variant: FileVariant): string {
  return variant.files.find((path) => /\.(safetensors|gguf)$/i.test(path)) ?? variant.files[0] ?? ''
}

/**
 * Path evidence for a file deep in a repo: ComfyUI-style folders can sit below other folders
 * (`split_files/diffusion_models/…`), so the path is read from each folder down until one names a
 * kind; the file name's family hints count either way.
 */
function claimsFromRepoPath(path: string): Claim[] {
  const segments = path.split('/')
  for (let start = 0; start < segments.length - 1; start++) {
    const claims = claimsFromPath(segments.slice(start).join('/'))
    if (claims.some((claim) => claim.attr === 'kind')) return claims
  }
  return claimsFromPath(segments.at(-1) ?? path)
}

/**
 * What a variant is and which targets can use it, before anything downloads: its own path says
 * kind and family when it can (a repo of separate components: `diffusion_models/…`,
 * `text_encoders/…`), else the model's (`base`: the header preflight of the selected files, or the
 * source's own reading). Projectors are `llm-projector`; GGUF quants carry `gguf:<quant>` precision.
 */
export function variantFits(variant: FileVariant, base: { kind: Kind | null; family: string | null }, targets: Target[]): Fit[] {
  const claims = claimsFromRepoPath(mainPath(variant))
  const pathKind = claims.find((claim) => claim.attr === 'kind')?.value as Kind | undefined
  // the file's own family hints, resolved through the lineage (the more specific wins); the model's when it has none
  const pathFamily = claims.some((claim) => claim.attr === 'family') ? classify(claims).family : null
  const kind: Kind | null = variant.role === 'projector' ? 'llm-projector' : pathKind ?? base.kind
  if (!kind) return []
  const precision = variant.format === 'gguf' && variant.quantization ? `gguf:${variant.quantization}` : variant.quantization ?? null
  return fitsFor({ kind, family: pathFamily ?? base.family, format: variant.format, precision }, targets)
}
