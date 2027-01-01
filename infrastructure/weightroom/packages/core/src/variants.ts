/**
 * Converted copies of installed models (variants): what a host's engine runs best, made once from a model the library
 * already has and kept beside it as its own record (`origin.via: 'convert'`). The table (`variants.json`) is research
 * data: which layers each family's official converted files convert, how, and the quote that shows it; do not change
 * its layers, formats or quotes by hand. Pure: the library's converter applies it (`library/src/convert.ts`), the
 * formats package does the math (`formats/src/convrot.ts`). No family-specific branches in code.
 */

import table from './variants.json' with { type: 'json' }
import { familyLineage } from './families.ts'
import type { Kind } from './types.ts'

export type VariantFamily = { kinds: Kind[]; layers: string[]; sources: { url: string; quote: string }[] }

export type VariantRecipe = {
  label: string
  description: string
  /** added to the file name of the converted copy (`qwen.safetensors` → `qwen.int8-convrot.safetensors`) */
  suffix: string
  groupSize: number
  /** the `comfy_quant` text every converted layer carries, as the official files write it */
  comfyQuant: string
  /** the dtypes a weight is converted from (fp8 ones multiplied out by their scales first); a file already in INT8 is left alone */
  fromDtypes: string[]
  /** loader prefixes a checkpoint may put before the tensor names the layer patterns match */
  loaderPrefixes: string[]
  /** per family: the kinds it converts and the layers (patterns over names without prefix or `.weight`) */
  families: Record<string, VariantFamily>
}

export const VARIANTS = (table as unknown as { recipes: Record<string, VariantRecipe> }).recipes

export const variantRecipe = (id: string): VariantRecipe | null => Object.hasOwn(VARIANTS, id) ? VARIANTS[id] : null

/** What a recipe converts in a model of this kind and family (its own family, else the nearest it descends from); null when it converts nothing there. */
export function variantPlan(recipe: VariantRecipe, kind: Kind | null, family: string | null): (VariantFamily & { family: string }) | null {
  if (!kind || !family) return null
  for (const id of familyLineage(family)) {
    const entry = recipe.families[id]
    if (entry) return entry.kinds.includes(kind) ? { ...entry, family: id } : null
  }
  return null
}

/** The converted copy's file name: the recipe's suffix before the extension (`a/qwen.safetensors` → `a/qwen.int8-convrot.safetensors`). */
export function variantFileName(name: string, recipe: Pick<VariantRecipe, 'suffix'>): string {
  const dot = name.lastIndexOf('.')
  const slash = name.lastIndexOf('/')
  return dot > slash ? `${name.slice(0, dot)}.${recipe.suffix}${name.slice(dot)}` : `${name}.${recipe.suffix}`
}

/** Which tensor a recipe quantizes: its layer (the name without loader prefix and `.weight`) matches one of the plan's patterns. */
export function quantizesTensor(recipe: Pick<VariantRecipe, 'loaderPrefixes'>, plan: Pick<VariantFamily, 'layers'>, name: string): boolean {
  if (!name.endsWith('.weight')) return false
  const prefix = recipe.loaderPrefixes.find((item) => name.startsWith(item)) ?? ''
  const layer = name.slice(prefix.length, -'.weight'.length)
  return plan.layers.some((pattern) => new RegExp(pattern).test(layer))
}
