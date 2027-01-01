import { type ComponentRef, type ForgeComposeSpec, type ForgeDraft, type ForgeRuntimeSpec, type RackLora, type Signature } from '../contracts/types'
import { moduleKey } from './trace'

/**
 * Forge composition: a draft is its signatures' components (times each part's scale) plus extra components; equal
 * components add and a negative scale subtracts. The same list previews as a runtime spec over the source LoRAs.
 */

type Source = { name: string; sha256: string }
type Chosen = { ref: ComponentRef; scale: number }

const refKey = (ref: ComponentRef) => `${ref.sha256}|${moduleKey(ref.block, ref.module)}|${ref.k}`
const round = (value: number) => Math.round(value * 1e6) / 1e6

/** The draft's components, deduped, scales summed; a net zero is dropped, negatives are kept. */
export function draftComponents(draft: Pick<ForgeDraft, 'parts' | 'extra'>, signatures: readonly Signature[]): Chosen[] {
  const merged = new Map<string, Chosen>()
  const add = (ref: ComponentRef, scale: number) => {
    const key = refKey(ref)
    const known = merged.get(key)
    if (known) known.scale += scale
    else merged.set(key, { ref, scale })
  }
  for (const part of draft.parts) {
    const signature = signatures.find((item) => item.id === part.signature)
    if (signature) for (const component of signature.components) add(component.ref, component.scale * part.scale)
  }
  for (const item of draft.extra) add(item.ref, item.scale)
  return [...merged.values()].map((item) => ({ ...item, scale: round(item.scale) })).filter((item) => item.scale !== 0)
}

const slug = (text: string) => text.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'forge'

/** The spec `AIStudioForgeCompose` takes. `sources` names the LoRAs the components come from (by sha256). */
export function composeSpec(draft: ForgeDraft, signatures: readonly Signature[], sources: readonly Source[]): ForgeComposeSpec {
  const chosen = draftComponents(draft, signatures)
  const used: Source[] = []
  for (const item of chosen) {
    if (!used.some((source) => source.sha256 === item.ref.sha256)) used.push({ sha256: item.ref.sha256, name: sources.find((source) => source.sha256 === item.ref.sha256)?.name ?? item.ref.sha256 })
  }
  const { form } = draft
  return {
    sources: used.map(({ name, sha256 }) => ({ name, sha256 })),
    components: chosen.map((item) => ({ source: used.findIndex((source) => source.sha256 === item.ref.sha256), module: moduleKey(item.ref.block, item.ref.module), k: item.ref.k, scale: item.scale })),
    rank: draft.rank,
    metadata: { name: form.name, description: form.description, triggers: form.triggers.join(', '), tags: form.tags.join(', '), strength: String(form.strength) },
    filename: slug(form.name),
  }
}

/** The rank a spec forges at: the most components any one module holds (exact), or the draft's compression rank. */
export function estimateRank(spec: Pick<ForgeComposeSpec, 'components' | 'rank'>): { exact: number; rank: number; modules: number } {
  const counts = new Map<string, number>()
  for (const item of spec.components) counts.set(item.module, (counts.get(item.module) ?? 0) + 1)
  const exact = Math.max(0, ...counts.values())
  return { exact, rank: spec.rank === null ? exact : Math.min(spec.rank, exact), modules: counts.size }
}

/** A draft as a virtual LoRA: its compose spec, the source LoRAs by sha256 and the strength to preview it at. */
export type VirtualDraft = { spec: ForgeComposeSpec; sources: readonly RackLora[]; strength: number }

/** The spec `AIStudioForgeRuntime` takes. A virtual draft replaces the rack: its sources with only the chosen components on
 * (`only`: a module the draft does not take, in a block or a global layer, stays off). */
export function runtimeSpecFor(rack: readonly RackLora[], virtualDraft?: VirtualDraft): ForgeRuntimeSpec {
  if (virtualDraft) {
    const { spec } = virtualDraft
    const loras: ForgeRuntimeSpec['loras'] = []
    spec.sources.forEach((source, index) => {
      const lora = virtualDraft.sources.find((item) => item.sha256 === source.sha256)
      const components: Record<string, number[]> = {}
      const scales: Record<string, Record<string, number>> = {}
      for (const item of spec.components) {
        if (item.source !== index) continue
        ;(components[item.module] ??= []).push(item.k)
        ;(scales[item.module] ??= {})[String(item.k)] = item.scale
      }
      for (const list of Object.values(components)) list.sort((a, b) => a - b)
      loras.push({ name: lora?.lora ?? source.name, strength: virtualDraft.strength, only: true, components, scales })
    })
    return { loras }
  }
  return {
    loras: rack.filter((lora) => !lora.muted && lora.strength !== 0).map((lora) => ({
      name: lora.lora, strength: lora.strength,
      ...(lora.blocks ? { blocks: lora.blocks } : {}),
      ...(lora.components ? { components: lora.components } : {}),
    })),
  }
}
